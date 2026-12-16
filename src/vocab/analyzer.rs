//! Text analysis pipeline: tokenize, lowercase, stem, vocabulary lookup.
//!
//! [`TextAnalyzer`] provides document and query analysis:
//! - Document analysis grows the vocabulary as new terms are encountered
//! - Query analysis does NOT grow the vocabulary (unknown terms are skipped)

#[cfg(feature = "analysis")]
use std::collections::{HashMap, HashSet};
#[cfg(feature = "analysis")]
use std::ops::Range;
#[cfg(feature = "analysis")]
use std::path::Path;

use serde::{Deserialize, Serialize};
#[cfg(feature = "analysis")]
use unicode_segmentation::UnicodeSegmentation;

#[cfg(feature = "analysis")]
use crate::base::TermIndex;
#[cfg(feature = "analysis")]
use crate::query::{parse_matchop_sources, OperatorSource, QueryError, QueryNode, Resolved};

#[cfg(feature = "analysis")]
use super::stemmer::Stemmer;
#[cfg(feature = "analysis")]
use super::Vocabulary;

/// A token as output by a tokenizer (lowercased/normalized, not stemmed),
/// with the bytes of the text it comes from
///
/// The text is empty for a token that the analyzer discards whatever the
/// stop word list (part-of-speech filter of the Lucene Japanese/Korean
/// analyzers, token longer than Lucene's limit); it still has a position.
#[cfg(feature = "analysis")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpannedToken {
    /// Normalized text
    pub text: String,
    /// Bytes of the original (not normalized) text
    pub span: Range<usize>,
}

#[cfg(feature = "analysis")]
impl SpannedToken {
    pub(crate) fn new(text: impl Into<String>, span: Range<usize>) -> Self {
        Self {
            text: text.into(),
            span,
        }
    }
}

/// What query analysis makes of one token of the text (see
/// [`TextAnalyzer::analyze_query_tokens`])
#[cfg(feature = "analysis")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueryToken {
    /// Bytes of the query this token comes from: the whole token as split by
    /// the tokenizer, including what normalization and stemming remove
    pub span: Range<usize>,
    /// The term looked up in the vocabulary; for a stop word, the form that
    /// matched the stop word list (not stemmed if removed before stemming),
    /// or an empty string if the token was discarded without using that list
    /// (see [`SpannedToken`])
    pub term: String,
    /// Term id, stop word or unknown term
    pub resolved: Resolved,
}

/// A token of a structured query (see [`TextAnalyzer::analyze_matchop`])
#[cfg(feature = "analysis")]
#[derive(Debug, Clone, PartialEq)]
pub struct MatchopToken {
    /// The token, its bytes being relative to the whole query string
    pub token: QueryToken,
    /// Operator it belongs to (index in [`MatchopAnalysis::operators`]),
    /// `None` at the top level
    pub parent: Option<usize>,
    /// Its weight in the parent `#combine` (1 elsewhere)
    pub weight: f32,
    /// Whether this is a term of the query that is searched
    pub used: bool,
}

/// A parsed structured query, with the origin of each of its parts
#[cfg(feature = "analysis")]
#[derive(Debug, Clone, PartialEq)]
pub struct MatchopAnalysis {
    /// The query, as searched
    pub node: QueryNode,
    /// The operators, in text order (parents before children)
    pub operators: Vec<OperatorSource>,
    /// The tokens, in text order
    pub tokens: Vec<MatchopToken>,
}

/// Stem each stop word so it can be matched against already-stemmed tokens.
/// See [`TextAnalyzer::stemmed_stop_words`] for why this exists.
#[cfg(feature = "analysis")]
fn stem_stop_words(stemmer: &dyn Stemmer, stop_words: &[&str]) -> HashSet<String> {
    stop_words
        .iter()
        .map(|w| stemmer.stem(&w.to_lowercase()))
        .collect()
}

/// Which of PISA's three token types matched at a lexer position, used only
/// to break a length tie between candidates in [`pisa_tokenize`] (PISA's
/// lexer combinator picks the longest match, and among equal-length matches
/// the one declared first -- see the `Lexer::Lexer()` constructor in PISA's
/// `src/tokenizer.cpp`). Declaration order there is Abbreviature,
/// Possessive, Term, so that's the tiebreak order here too.
#[cfg(feature = "analysis")]
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum PisaTokenKind {
    Abbreviature,
    Possessive,
    Term,
}

/// Faithful reimplementation of PISA's `EnglishTokenStream` tokenizer
/// (`pisa`'s `src/tokenizer.cpp`) -- a from-scratch ASCII lexer over the raw
/// text, not a filter layered on UAX#29 word-splitting. UAX#29 and PISA's
/// lexer disagree on where a "word" even starts and ends (not just on
/// apostrophes), so composing the two the way [`Tokenizer::LuceneEnglish`]
/// composes with UAX#29 would silently diverge from real PISA output. Three
/// token types, tried at every position and resolved by longest match (see
/// [`PisaTokenKind`] for the tie-break order):
///
/// - **Abbreviature** `([a-zA-Z]+\.){2,}`: two or more letter-runs each
///   followed by a period (`"U.S.A."`, `"e.g."`) -- periods are stripped:
///   `"U.S.A."` -> `"usa"`.
/// - **Possessive** `[a-zA-Z0-9]+('[a-zA-Z]+)`: an alphanumeric run,
///   *any* apostrophe, then one or more letters -- kept only up to (not
///   including) the apostrophe: `"don't"` -> `"don"`, `"it's"` -> `"it"`,
///   `"o'brien"` -> `"o"` (not just a trailing `'s`, unlike Lucene).
/// - **Term** `[a-zA-Z0-9]+`: a plain alphanumeric run. Digits and letters
///   are one character class here, and a period is *not* part of a number
///   (unlike UAX#29): `"3.14"` -> two tokens, `"3"` and `"14"`.
///
/// Anything matching none of these (including any non-ASCII character --
/// PISA's classes are plain `[a-zA-Z0-9]`, no Unicode support) is a single
/// skipped "NotValid" character, same as whitespace/punctuation. Output is
/// lowercased here (empirically confirmed to happen somewhere in a real
/// PISA build's indexing pipeline, even though `EnglishTokenStream` itself
/// doesn't call out a lowercasing step -- see the analyzer module's
/// pipeline-comparison notes) since [`TextAnalyzer`] always indexes
/// lowercased text regardless of tokenizer.
#[cfg(feature = "analysis")]
fn pisa_tokenize(text: &str) -> Vec<SpannedToken> {
    let (starts, chars): (Vec<usize>, Vec<char>) = text.char_indices().unzip();
    let n = chars.len();

    let alpha_run = |from: usize| -> usize {
        let mut j = from;
        while j < n && chars[j].is_ascii_alphabetic() {
            j += 1;
        }
        j
    };
    let alnum_run = |from: usize| -> usize {
        let mut j = from;
        while j < n && chars[j].is_ascii_alphanumeric() {
            j += 1;
        }
        j
    };

    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        // Abbreviature: ([a-zA-Z]+\.){2,}, greedy.
        let abbrev_end = {
            let mut j = i;
            let mut groups = 0u32;
            loop {
                let after_alpha = alpha_run(j);
                if after_alpha == j || after_alpha >= n || chars[after_alpha] != '.' {
                    break;
                }
                j = after_alpha + 1;
                groups += 1;
            }
            if groups >= 2 {
                j
            } else {
                i
            }
        };

        // Possessive: [a-zA-Z0-9]+('[a-zA-Z]+).
        let possessive_end = {
            let after_alnum = alnum_run(i);
            if after_alnum > i && after_alnum < n && chars[after_alnum] == '\'' {
                let after_letters = alpha_run(after_alnum + 1);
                if after_letters > after_alnum + 1 {
                    after_letters
                } else {
                    i
                }
            } else {
                i
            }
        };

        // Term: [a-zA-Z0-9]+.
        let term_end = alnum_run(i);

        let candidates = [
            (abbrev_end, PisaTokenKind::Abbreviature),
            (possessive_end, PisaTokenKind::Possessive),
            (term_end, PisaTokenKind::Term),
        ];
        match candidates
            .into_iter()
            .filter(|&(end, _)| end > i)
            .max_by_key(|&(end, kind)| (end, std::cmp::Reverse(kind)))
        {
            None => i += 1, // NotValid: skip one character.
            Some((end, kind)) => {
                let span: String = chars[i..end].iter().collect();
                let token = match kind {
                    PisaTokenKind::Abbreviature => {
                        span.chars().filter(|&c| c != '.').collect::<String>()
                    }
                    PisaTokenKind::Possessive => {
                        let cut = span.find('\'').expect("possessive match has an apostrophe");
                        span[..cut].to_string()
                    }
                    PisaTokenKind::Term => span,
                };
                if !token.is_empty() {
                    let end_byte = starts.get(end).copied().unwrap_or(text.len());
                    out.push(SpannedToken::new(token.to_lowercase(), starts[i]..end_byte));
                }
                i = end;
            }
        }
    }
    out
}

/// Which pipeline stage(s) stop words are checked at.
///
/// impact-index is meant to match reference pipelines that disagree about
/// *when* stop words are removed relative to stemming:
///
/// - Real Lucene (`EnglishAnalyzer`, wrapped by Anserini/Pyserini):
///   `StopFilter` runs before `PorterStemFilter` -- stop words are checked
///   exactly once, pre-stem.
/// - Real Terrier 5 (compared against for the Terrier-aligned pipeline):
///   default `termpipelines=Stopwords,PorterStemmer` -- `Stopwords` also
///   runs before the stemmer, checked once, pre-stem, against the raw
///   list. Verified by dumping an isolated Terrier 5 index's lexicon
///   directly (e.g. "because" is absent outright, never appearing as a
///   stemmed "becaus").
/// - PISA's own native CLI (`pisa-engine/pisa`, `tools/app.cpp`'s
///   `Analyzer::text_analyzer`) does the opposite: it appends
///   `StopWordRemover` *after* the stemmer, comparing the already-stemmed
///   token against the literal, never-separately-stemmed word list --
///   checked once, post-stem. Note this is PISA's native indexing tool,
///   not `pyterrier_pisa` (the Python wrapper used for this project's PISA
///   benchmark comparisons): that wrapper's `PisaIndex.index()` never
///   removes stop words from the persisted index at all -- its `stops=`
///   parameter only prunes stop words from the *query* at retrieval time
///   (verified: "Dropping 0 terms" logged regardless of the setting). So
///   there is no real index to "match" on the PISA side of that
///   comparison; only Terrier 5's is reproducible here, hence `PreStem`.
///
/// No real system checks both stages. impact-index historically did (see
/// `dcc4b20`), which is only correct for an arbitrary custom list with no
/// declared family -- see [`Self::Both`].
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[serde(rename_all = "kebab-case")]
pub enum StopWordFilterMode {
    /// Check the raw (pre-stem) token only. Matches real Lucene and real
    /// Terrier 5: exactly one `StopFilter`/`Stopwords` pass, before
    /// stemming. Used by both the `"lucene"` and `"terrier"` presets.
    PreStem,
    /// Check the stemmed token, against the *raw* (unstemmed) stop word
    /// set. Matches PISA's own native CLI indexing tool (not the
    /// `pyterrier_pisa` wrapper this project benchmarks against, which
    /// never removes stop words from its index at all -- see the module
    /// doc above). Not used by any built-in preset; available for direct
    /// use via [`Self::set_stop_words_filter_mode`] if ever needed.
    PostStem,
    /// Check both: the raw token pre-stem, then the stemmed token against
    /// a pre-stemmed copy of the list post-stem. This is the historical
    /// (pre-family) impact-index behavior. Kept as the default for a
    /// custom `stop_words=[...]` list -- there's no single correct
    /// reference pipeline for an arbitrary list -- and for any
    /// `AnalyzerConfig` serialized before this enum existed, so on-disk
    /// indices keep reproducing the results they were actually built with.
    #[default]
    Both,
}

/// Tokenizer variant governing word-splitting rules.
///
/// `Standard` splits on UAX#29 word boundaries only. `LuceneEnglish` does
/// the same splitting, then additionally strips a trailing English
/// possessive ('s) before lowercasing -- matching Lucene's `EnglishAnalyzer`
/// tokenizer chain (`StandardTokenizer` -> `EnglishPossessiveFilter`). This
/// is a tokenizer-stage concern, not a stemming one: Porter/Snowball are
/// defined on already-clean word forms and never see the apostrophe, so
/// `LuceneEnglish` can be paired with any stemmer (or none).
///
/// `PisaEnglish` matches PISA's own `EnglishTokenStream`
/// (`src/tokenizer.cpp`), which is *not* Lucene's rule: PISA's lexer has a
/// single `[a-zA-Z0-9]+('[a-zA-Z]+)` "Possessive" token type and, on a
/// match, keeps only the substring before the *first* apostrophe -- for any
/// apostrophe, not just a trailing `'s`. So `"don't"` -> `"don"`,
/// `"it's"` -> `"it"`, `"o'brien"` -> `"o"`, not just `"king's"` ->
/// `"king"`. This is what both PISA and (per Kamphuis et al.'s
/// reproducibility survey) Terrier's own tokenizer do, and it matters: ~18%
/// of MS MARCO passages contain at least one such token, so pairing
/// Snowball/Terrier-stopwords with `LuceneEnglish` (as impact-index did
/// before this variant existed) silently mismatches PISA/Terrier on a large
/// fraction of the collection's vocabulary, not just on possessives.
///
/// `Icu` follows UAX#29 too, but segments runs of scripts written without
/// spaces (Han, Kana, Thai, Lao, Khmer, Burmese) into dictionary words with
/// ICU4X's word segmenter, the way Lucene's ICU-based tokenizers do --
/// `Standard` would turn them into one token per character. Default for
/// those languages (see [`Tokenizer::default_for_language`]).
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[serde(rename_all = "kebab-case")]
pub enum Tokenizer {
    #[default]
    Standard,
    LuceneEnglish,
    PisaEnglish,
    Icu,
    /// A Lucene language analyzer (see [`super::lucene`]), selected by the
    /// config's language -- set with [`TextAnalyzer::set_lucene_chain`]
    Lucene,
}

#[cfg(feature = "analysis")]
impl Tokenizer {
    /// Tokenizer used when none is requested explicitly: `LuceneEnglish`
    /// for English, `Icu` for languages written without spaces, `Standard`
    /// otherwise.
    pub fn default_for_language(language: &str) -> Self {
        let lang = super::language::normalize_language(language);
        if lang == "english" {
            Tokenizer::LuceneEnglish
        } else if super::language::needs_word_segmentation(&lang) {
            Tokenizer::Icu
        } else {
            Tokenizer::Standard
        }
    }
}

impl std::str::FromStr for Tokenizer {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().replace('_', "-").as_str() {
            "standard" => Ok(Tokenizer::Standard),
            "lucene-english" => Ok(Tokenizer::LuceneEnglish),
            "pisa-english" => Ok(Tokenizer::PisaEnglish),
            "icu" => Ok(Tokenizer::Icu),
            other => Err(format!(
                "Unknown tokenizer '{}', expected 'standard', 'lucene-english', \
                 'pisa-english' or 'icu'",
                other
            )),
        }
    }
}

/// Words of `text` per ICU4X's dictionary-based word segmenter (UAX#29
/// extended with dictionary segmentation of Han/Kana/Thai/Lao/Khmer/Burmese,
/// see [`super::icu`]). Segments are kept, like `unicode_words`, when they
/// contain an alphanumeric character: ICU4X's own word type is not usable
/// for that, as it tags some Devanagari words (e.g. "जा") as non-words.
/// Each word comes with its byte offset.
#[cfg(feature = "analysis")]
fn icu_words<'t>(
    segmenter: icu_segmenter::WordSegmenterBorrowed<'_>,
    text: &'t str,
) -> Vec<(usize, &'t str)> {
    let mut words = Vec::new();
    let mut last = 0;
    for boundary in segmenter.segment_str(text) {
        if boundary > last {
            let segment = &text[last..boundary];
            if segment.chars().any(char::is_alphanumeric) {
                words.push((last, segment));
            }
            last = boundary;
        }
    }
    words
}

/// The ICU word segmenter if `tokenizer` needs it
#[cfg(feature = "analysis")]
fn icu_segmenter_for(
    tokenizer: Tokenizer,
) -> std::io::Result<Option<icu_segmenter::WordSegmenterBorrowed<'static>>> {
    match tokenizer {
        Tokenizer::Icu => super::icu::word_segmenter().map(Some),
        _ => Ok(None),
    }
}

/// Analyzer configuration, serialized with the index for reproducibility.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct AnalyzerConfig {
    /// Stemmer type: "porter", "snowball", or "none"
    pub stemmer: String,
    /// Language (for snowball stemmer and stop words)
    pub language: String,
    /// Whether stop words are enabled. Kept for backward compatibility with
    /// indices built before `stop_words_list` existed; `stop_words_list`
    /// takes precedence whenever it's non-empty.
    pub stop_words: bool,
    /// The actual stop word list that was used, so query-time analysis
    /// (`PyTextAnalyzer::from_index`) can reconstruct the *exact* list a
    /// custom (non-default) `stop_words=[...]` build used, instead of
    /// silently substituting the language's built-in default list.
    /// `#[serde(default)]` so indices built before this field existed still
    /// deserialize (as an empty list, falling back to the old `stop_words`
    /// bool + built-in-list behavior).
    #[serde(default)]
    pub stop_words_list: Vec<String>,
    /// Which stop word family (`"lucene"` or `"terrier"`) `stop_words_list`
    /// was resolved from, e.g. `stop_words="terrier"` on `BOWIndexBuilder`.
    /// `None` for a custom `stop_words=[...]` list, no stop words, or an
    /// index built before this field existed. Purely informational: reload
    /// always uses the exact words in `stop_words_list` (or, for the oldest
    /// configs predating that field, falls back to the Lucene list for
    /// `language` -- see `PyTextAnalyzer::from_index`), so a missing family
    /// never changes which words are actually applied.
    #[serde(default)]
    pub stop_words_family: Option<String>,
    /// Which pipeline stage(s) stop words are filtered at (see
    /// [`StopWordFilterMode`]). `#[serde(default)]` (-> [`StopWordFilterMode::Both`])
    /// so any config serialized before this field existed keeps reproducing
    /// the old "check both" behavior on reload -- this is a real behavior
    /// change for the `"lucene"`/`"terrier"` presets, and existing on-disk
    /// indices built with them must not silently change query results.
    #[serde(default)]
    pub stop_words_filter_mode: StopWordFilterMode,
    /// Extra stop words checked only at query time, never at index time --
    /// unlike `stop_words_list`, which applies to both. Used by
    /// `pipeline="terrier-pisa"`: PISA's own index, as built by the
    /// `pyterrier_pisa` wrapper commonly compared against, never filters
    /// stop words from what it stores, but its own query processing does
    /// exclude them (verified: querying it with only stop words returns no
    /// results). Indexing with none but querying as if Terrier's list
    /// applied reproduces that asymmetry. Checked pre-stem, against the raw
    /// token, same as `PreStem` mode's index-time check. `#[serde(default)]`
    /// so older indices deserialize with none (no query-time-only
    /// filtering, the previous behavior).
    #[serde(default)]
    pub query_stop_words_list: Vec<String>,
    /// Deprecated, superseded by `tokenizer`. Still written (kept in sync
    /// with `tokenizer`) so indices built before `tokenizer` existed still
    /// deserialize correctly; read via [`Self::effective_tokenizer`], never
    /// directly.
    pub english_possessive_filter: bool,
    /// Tokenizer variant (word-splitting rules). `#[serde(default)]` so
    /// older indices (no `tokenizer` field) deserialize as `Standard` here
    /// and fall back to the legacy `english_possessive_filter` bool via
    /// [`Self::effective_tokenizer`].
    #[serde(default)]
    pub tokenizer: Tokenizer,
    /// Whether stop words removed at index time leave a gap in token
    /// positions (Lucene's position increments: `#1(new york)` does not
    /// match "new of york") or not (Terrier 5: positions only count kept
    /// tokens, so it does -- consistent with dropping the stop word from
    /// the query phrase too). Only affects positional indices.
    /// `#[serde(default = "default_true")]`: indices built before this
    /// field existed were built with gaps.
    #[serde(default = "default_true")]
    pub position_gaps: bool,
    /// Path of the morphological dictionary used to build the index (Lucene
    /// Japanese/Korean analyzers), used when reloading the analyzer unless
    /// overridden with [`super::lucene::morph::set_dictionary_path`]
    #[serde(default)]
    pub dictionary: Option<String>,
}

fn default_true() -> bool {
    true
}

impl Default for AnalyzerConfig {
    fn default() -> Self {
        Self {
            stemmer: "none".to_string(),
            language: "english".to_string(),
            stop_words: false,
            stop_words_list: Vec::new(),
            stop_words_family: None,
            stop_words_filter_mode: StopWordFilterMode::Both,
            query_stop_words_list: Vec::new(),
            english_possessive_filter: false,
            tokenizer: Tokenizer::Standard,
            position_gaps: true,
            dictionary: None,
        }
    }
}

impl AnalyzerConfig {
    /// Loads the analyzer config (`analyzer.cbor`) from an index's files,
    /// `None` if there is none (no analyzer was configured) or it cannot be
    /// read.
    pub fn try_load_from(files: &dyn crate::storage::IndexFiles) -> Option<AnalyzerConfig> {
        if !files.exists("analyzer.cbor") {
            return None;
        }
        let file = files.open("analyzer.cbor").ok()?;
        ciborium::de::from_reader(file).ok()
    }

    /// The tokenizer variant actually in effect, falling back to the
    /// legacy `english_possessive_filter` bool for indices built before
    /// `tokenizer` existed (that bool predates [`Tokenizer::PisaEnglish`],
    /// so it can only ever mean [`Tokenizer::LuceneEnglish`]).
    pub fn effective_tokenizer(&self) -> Tokenizer {
        match self.tokenizer {
            Tokenizer::PisaEnglish => Tokenizer::PisaEnglish,
            Tokenizer::LuceneEnglish => Tokenizer::LuceneEnglish,
            Tokenizer::Icu => Tokenizer::Icu,
            Tokenizer::Lucene => Tokenizer::Lucene,
            Tokenizer::Standard if self.english_possessive_filter => Tokenizer::LuceneEnglish,
            Tokenizer::Standard => Tokenizer::Standard,
        }
    }
}

/// Text analysis pipeline: tokenize -> possessive filter -> lowercase ->
/// [pre-stem stop words] -> stem -> [post-stem stop words] -> vocabulary
/// lookup. Which of the two stop-word checks actually run is governed by
/// [`StopWordFilterMode`] (see [`Self::is_pre_stem_stop_word`] and
/// [`Self::is_post_stem_stop_word`]) -- matching Lucene or Terrier requires
/// only the pre-stem check, and an arbitrary custom list runs both, for
/// backward compatibility.
#[cfg(feature = "analysis")]
pub struct TextAnalyzer {
    vocab: Vocabulary,
    stemmer: Box<dyn Stemmer>,
    stop_words: HashSet<String>,
    /// Stemmed form of each entry in `stop_words`, used by the post-stem
    /// check only in [`StopWordFilterMode::Both`] mode (custom lists / old
    /// configs) -- see [`Self::is_post_stem_stop_word`]. An inflected or
    /// misspelled variant of a stop word (e.g. "whats" instead of "what's")
    /// won't exact-match the raw stop word list, survives the pre-stem
    /// filter, and can then stem right back down to the stop word itself;
    /// this stem-aware check catches exactly (and only) that case.
    /// [`StopWordFilterMode::PostStem`] mode (Terrier/PISA) deliberately
    /// does *not* use this set -- it checks the stemmed token against the
    /// raw `stop_words` set instead, matching PISA's literal C++ behavior.
    stemmed_stop_words: HashSet<String>,
    /// Which pipeline stage(s) stop words are actually checked at. Defaults
    /// to [`StopWordFilterMode::Both`] (the historical behavior) in every
    /// constructor; callers that know their family (`BOWIndexBuilder`'s
    /// `"lucene"`/`"terrier"` presets) narrow it via
    /// [`Self::set_stop_words_filter_mode`].
    filter_mode: StopWordFilterMode,
    /// Extra stop words checked only in [`Self::analyze_query`], never in
    /// [`Self::analyze_doc`]/[`Self::analyze_doc_positional`] -- see
    /// [`AnalyzerConfig::query_stop_words_list`]. Checked pre-stem, against
    /// the raw token. Empty (no-op) unless explicitly set via
    /// [`Self::set_query_stop_words`].
    query_stop_words: HashSet<String>,
    /// Which tokenizer variant is active (word-splitting/apostrophe rules).
    active_tokenizer: Tokenizer,
    /// Lucene analyzer, when [`Tokenizer::Lucene`] is active
    lucene: Option<super::lucene::LuceneChain>,
    /// Word segmenter of [`Tokenizer::Icu`] (loaded with its data when that
    /// tokenizer is set, see [`super::icu::word_segmenter`])
    icu: Option<icu_segmenter::WordSegmenterBorrowed<'static>>,
    /// Analyzer config for serialization
    config: AnalyzerConfig,
}

#[cfg(feature = "analysis")]
impl TextAnalyzer {
    /// Create a new analyzer with the given stemmer (no stop words).
    pub fn new(stemmer: Box<dyn Stemmer>) -> Self {
        Self {
            vocab: Vocabulary::new(),
            stemmer,
            stop_words: HashSet::new(),
            stemmed_stop_words: HashSet::new(),
            filter_mode: StopWordFilterMode::Both,
            query_stop_words: HashSet::new(),
            active_tokenizer: Tokenizer::Standard,
            lucene: None,
            icu: None,
            config: AnalyzerConfig::default(),
        }
    }

    /// Create a new analyzer with the given stemmer and stop words.
    pub fn with_stop_words(stemmer: Box<dyn Stemmer>, stop_words: &[&str]) -> Self {
        let stemmed_stop_words = stem_stop_words(stemmer.as_ref(), stop_words);
        Self {
            vocab: Vocabulary::new(),
            stemmer,
            stop_words: stop_words.iter().map(|s| s.to_string()).collect(),
            stemmed_stop_words,
            filter_mode: StopWordFilterMode::Both,
            query_stop_words: HashSet::new(),
            active_tokenizer: Tokenizer::Standard,
            lucene: None,
            icu: None,
            config: AnalyzerConfig::default(),
        }
    }

    /// Create from an existing vocabulary and stemmer.
    pub fn with_vocab(vocab: Vocabulary, stemmer: Box<dyn Stemmer>) -> Self {
        Self {
            vocab,
            stemmer,
            stop_words: HashSet::new(),
            stemmed_stop_words: HashSet::new(),
            filter_mode: StopWordFilterMode::Both,
            query_stop_words: HashSet::new(),
            active_tokenizer: Tokenizer::Standard,
            lucene: None,
            icu: None,
            config: AnalyzerConfig::default(),
        }
    }

    /// Create from an existing vocabulary, stemmer, and stop words.
    pub fn with_vocab_and_stop_words(
        vocab: Vocabulary,
        stemmer: Box<dyn Stemmer>,
        stop_words: &[&str],
    ) -> Self {
        let stemmed_stop_words = stem_stop_words(stemmer.as_ref(), stop_words);
        Self {
            vocab,
            stemmer,
            stop_words: stop_words.iter().map(|s| s.to_string()).collect(),
            stemmed_stop_words,
            filter_mode: StopWordFilterMode::Both,
            query_stop_words: HashSet::new(),
            active_tokenizer: Tokenizer::Standard,
            lucene: None,
            icu: None,
            config: AnalyzerConfig::default(),
        }
    }

    /// Enable English possessive filter (strip 's from tokens).
    /// This matches Lucene's EnglishPossessiveFilter.
    pub fn set_english_possessive_filter(&mut self, enabled: bool) {
        self.set_tokenizer(if enabled {
            Tokenizer::LuceneEnglish
        } else {
            Tokenizer::Standard
        })
        .expect("non-ICU tokenizers need no data");
    }

    /// Set the tokenizer variant (word-splitting rules). See [`Tokenizer`].
    /// Uses a Lucene language analyzer for tokenization (the matching
    /// [`super::lucene::LuceneStemmer`] should be the analyzer's stemmer)
    pub fn set_lucene_chain(&mut self, chain: super::lucene::LuceneChain) {
        self.lucene = Some(chain);
        self.set_tokenizer(Tokenizer::Lucene)
            .expect("non-ICU tokenizers need no data");
    }

    ///
    /// [`Tokenizer::Icu`] loads its segmentation data (downloading it if
    /// needed, see [`super::icu::word_segmenter`]), hence the error.
    pub fn set_tokenizer(&mut self, tokenizer: Tokenizer) -> std::io::Result<()> {
        self.icu = icu_segmenter_for(tokenizer)?;
        self.active_tokenizer = tokenizer;
        self.config.tokenizer = tokenizer;
        self.config.english_possessive_filter = tokenizer == Tokenizer::LuceneEnglish;
        Ok(())
    }

    /// Whether index-time stop word removal leaves position gaps (see
    /// [`AnalyzerConfig::position_gaps`]). Persisted with the index.
    pub fn set_position_gaps(&mut self, gaps: bool) {
        self.config.position_gaps = gaps;
    }

    /// Set the analyzer config (for serialization).
    pub fn set_config(&mut self, config: AnalyzerConfig) {
        self.config = config;
    }

    /// Get the analyzer config.
    pub fn config(&self) -> &AnalyzerConfig {
        &self.config
    }

    /// Set which pipeline stage(s) stop words are actually checked at. See
    /// [`StopWordFilterMode`]. Also mirrored into `self.config` so it's
    /// persisted with the index.
    pub fn set_stop_words_filter_mode(&mut self, mode: StopWordFilterMode) {
        self.filter_mode = mode;
        self.config.stop_words_filter_mode = mode;
    }

    /// Set extra stop words checked only at query time (the `query_stop_words`
    /// field; see [`AnalyzerConfig::query_stop_words_list`]). Also mirrored
    /// into `self.config` so it's persisted with the index.
    pub fn set_query_stop_words(&mut self, words: &[&str]) {
        self.query_stop_words = words.iter().map(|s| s.to_string()).collect();
        self.config.query_stop_words_list = words.iter().map(|s| s.to_string()).collect();
    }

    /// Whether the raw (pre-stem) `token` should be dropped as a stop word.
    /// Applies for [`StopWordFilterMode::PreStem`] and
    /// [`StopWordFilterMode::Both`] -- not for
    /// [`StopWordFilterMode::PostStem`] (Terrier/PISA), which checks only
    /// after stemming, in [`Self::is_post_stem_stop_word`].
    fn is_pre_stem_stop_word(&self, token: &str) -> bool {
        matches!(
            self.filter_mode,
            StopWordFilterMode::PreStem | StopWordFilterMode::Both
        ) && self.stop_words.contains(token)
    }

    /// Whether an already-stemmed token should be dropped as a stop word.
    /// Mode-dependent (see [`StopWordFilterMode`]):
    /// - `PreStem` (Lucene and Terrier presets): never -- both check stop
    ///   words exactly once, pre-stem, in [`Self::is_pre_stem_stop_word`].
    /// - `PostStem` (PISA's native CLI, not a preset default): the stemmed
    ///   token against the *raw* `stop_words` set -- PISA's
    ///   `StopWordRemover` runs after its stemmer and compares against the
    ///   literal, never-separately-stemmed word list.
    /// - `Both` (custom list, or a config predating this enum): the stemmed
    ///   token against `stemmed_stop_words`, a pre-stemmed copy of the list
    ///   -- the historical impact-index behavior, unchanged for callers
    ///   without a named family.
    fn is_post_stem_stop_word(&self, stemmed: &str) -> bool {
        match self.filter_mode {
            StopWordFilterMode::PreStem => false,
            StopWordFilterMode::PostStem => self.stop_words.contains(stemmed),
            StopWordFilterMode::Both => self.stemmed_stop_words.contains(stemmed),
        }
    }

    /// Lowercase a token and, if [`Tokenizer::LuceneEnglish`] is active,
    /// strip a *trailing* possessive `'s` suffix (straight U+0027, curly
    /// U+2019, or fullwidth U+FF07), matching Lucene's
    /// `EnglishPossessiveFilter`. Not used for [`Tokenizer::PisaEnglish`]
    /// -- see [`pisa_tokenize`], which replaces UAX#29 splitting entirely
    /// rather than post-processing its output.
    fn normalize_token(&self, t: &str) -> String {
        let lowered = t.to_lowercase();
        if self.active_tokenizer == Tokenizer::LuceneEnglish
            && (lowered.ends_with("'s")
                || lowered.ends_with("\u{2019}s")
                || lowered.ends_with("\u{ff07}s"))
        {
            // Remove last 2 chars (apostrophe + s)
            let end = lowered.len() - "'s".len();
            // Curly apostrophes are multi-byte, find the right cut point
            let cut = lowered
                .rfind(|c: char| c == '\'' || c == '\u{2019}' || c == '\u{ff07}')
                .unwrap_or(end);
            lowered[..cut].to_string()
        } else {
            lowered
        }
    }

    /// Split `text` into raw (not yet stop-word-filtered) tokens, in
    /// document order. [`Tokenizer::PisaEnglish`] uses [`pisa_tokenize`]
    /// directly on the raw text (its period/apostrophe rules don't compose
    /// with UAX#29 splitting -- see that function); every other variant
    /// splits on UAX#29 word boundaries first, then applies
    /// [`Self::normalize_token`] per word. Each token has the bytes of
    /// `text` it comes from, whatever normalization does to its length.
    fn raw_tokens(&self, text: &str) -> Vec<SpannedToken> {
        let normalize = |(start, word): (usize, &str)| {
            SpannedToken::new(self.normalize_token(word), start..start + word.len())
        };
        match self.active_tokenizer {
            Tokenizer::PisaEnglish => pisa_tokenize(text),
            Tokenizer::Lucene => self
                .lucene
                .as_ref()
                .expect("Lucene tokenizer without a Lucene analyzer")
                .spanned_tokens(text),
            Tokenizer::Icu => {
                icu_words(self.icu.expect("ICU tokenizer without its segmenter"), text)
                    .into_iter()
                    .map(normalize)
                    .collect()
            }
            Tokenizer::Standard | Tokenizer::LuceneEnglish => {
                text.unicode_word_indices().map(normalize).collect()
            }
        }
    }

    /// Tokenize text (see [`Self::raw_tokens`]), then apply the pre-stem
    /// stop word check (see [`Self::is_pre_stem_stop_word`]) -- keeping
    /// each surviving token's pre-filtering index as its position. This
    /// creates position gaps across removed stopwords (Lucene's
    /// position-increment behavior), which is required for correct phrase
    /// semantics: `#1(new york)` must not match "new the york".
    fn tokenize_indexed(&self, text: &str) -> Vec<(String, u32)> {
        self.raw_tokens(text)
            .into_iter()
            .enumerate()
            .map(|(i, t)| (t.text, i as u32))
            .filter(|(s, _)| !s.is_empty() && !self.is_pre_stem_stop_word(s))
            .collect()
    }

    /// Tokenize text using UAX#29 word boundaries (matching Lucene's StandardTokenizer),
    /// then apply possessive filter, lowercase, and stop words.
    fn tokenize(&self, text: &str) -> Vec<String> {
        self.tokenize_indexed(text)
            .into_iter()
            .map(|(t, _)| t)
            .collect()
    }

    /// Analyze document text: tokenize, stem, compute TF, grow vocabulary.
    ///
    /// Returns `(term_indices, tf_values)` suitable for indexing.
    pub fn analyze_doc(&mut self, text: &str) -> (Vec<TermIndex>, Vec<f32>) {
        // Terms in order of first occurrence, so that the vocabulary grows
        // deterministically (see `tokenize_and_stem`)
        let mut term_indices = Vec::new();
        let mut tf_values = Vec::new();
        for (term, tf) in self.tokenize_and_stem(text) {
            term_indices.push(self.vocab.get_or_insert(&term));
            tf_values.push(tf);
        }

        (term_indices, tf_values)
    }

    /// Analyze document text like [`Self::analyze_doc`], but also record
    /// each stemmed term's token positions instead of collapsing them to a
    /// count.
    ///
    /// Returns `(term_index, positions)` pairs, one per distinct term.
    /// `positions` is sorted ascending (tokens are processed in text
    /// order); tf for a term is `positions.len()`.
    pub fn analyze_doc_positional(&mut self, text: &str) -> Vec<(TermIndex, Vec<u32>)> {
        self.tokenize_and_stem_positional(text)
            .into_iter()
            .map(|(term, positions)| (self.vocab.get_or_insert(&term), positions))
            .collect()
    }

    /// Analyze query text: tokenize, stem, lookup in vocabulary.
    ///
    /// Does NOT grow vocabulary — unknown terms are skipped. Also applies
    /// `query_stop_words` (pre-stem, raw token) on top of the usual
    /// pre/post-stem checks -- query-only filtering that never affects
    /// indexing, see `query_stop_words`'s doc comment.
    /// Returns a map from TermIndex to TF (for boosting).
    pub fn analyze_query(&self, text: &str) -> HashMap<TermIndex, f32> {
        let mut query: HashMap<TermIndex, f32> = HashMap::new();
        for token in self.query_tokens(text) {
            if let Resolved::Term(idx) = token.resolved {
                *query.entry(idx).or_insert(0.0) += 1.0;
            }
        }
        query
    }

    /// Every token of a query in text order -- stop words and unknown terms
    /// included -- with the bytes of `text` it comes from. Counting the
    /// [`Resolved::Term`] gives [`Self::analyze_query`] (same code path).
    ///
    /// Tokens may overlap (bigrams of the Lucene CJK analyzer) or share the
    /// same bytes (Korean words analyzed into morphemes that are not
    /// substrings of the word).
    pub fn analyze_query_tokens(&self, text: &str) -> Vec<QueryToken> {
        self.query_tokens(text).collect()
    }

    /// The query pipeline, shared by everything that analyzes a query
    fn query_tokens<'s>(&'s self, text: &str) -> impl Iterator<Item = QueryToken> + 's {
        self.raw_tokens(text)
            .into_iter()
            .map(|SpannedToken { text, span }| {
                let (term, resolved) = if text.is_empty()
                    || self.is_pre_stem_stop_word(&text)
                    || self.query_stop_words.contains(&text)
                {
                    (text, Resolved::Stopword)
                } else {
                    let stemmed = self.stemmer.stem(&text);
                    let resolved = if self.is_post_stem_stop_word(&stemmed) {
                        Resolved::Stopword
                    } else {
                        self.vocab
                            .get(&stemmed)
                            .map_or(Resolved::Unknown, Resolved::Term)
                    };
                    (stemmed, resolved)
                };
                QueryToken {
                    span,
                    term,
                    resolved,
                }
            })
    }

    /// Resolves a single matchop query token: [`Resolved::Stopword`] if
    /// analysis removes it entirely (stop word, or no token at all),
    /// [`Resolved::Term`] for its (first) term if in the vocabulary,
    /// [`Resolved::Unknown`] otherwise.
    ///
    /// The other terms of the token, if any, are ignored by the search (see
    /// [`Self::analyze_matchop`] to know which).
    pub fn resolve_query_token(&self, token: &str) -> Resolved {
        Self::resolve_leaf(&self.analyze_query_tokens(token)).0
    }

    /// How a matchop query token is resolved given its analysis (see
    /// [`Self::resolve_query_token`]), and which of `tokens` gives its term
    fn resolve_leaf(tokens: &[QueryToken]) -> (Resolved, Option<usize>) {
        let known = |t: &QueryToken| matches!(t.resolved, Resolved::Term(_));
        if let Some(ix) = tokens.iter().position(known) {
            (tokens[ix].resolved, Some(ix))
        } else if tokens.iter().any(|t| t.resolved == Resolved::Unknown) {
            (Resolved::Unknown, None)
        } else {
            (Resolved::Stopword, None)
        }
    }

    /// Parses a matchop query (see [`crate::query::parse_matchop`]) as the
    /// search does, keeping which bytes of `text` give which operator and
    /// which term. The terms in [`MatchopAnalysis::node`] are exactly those
    /// of the tokens marked as used.
    pub fn analyze_matchop(&self, text: &str) -> Result<MatchopAnalysis, QueryError> {
        let parsed = parse_matchop_sources(text, &|tok| self.resolve_query_token(tok))?;
        let mut tokens = Vec::new();
        for leaf in parsed.leaves {
            let leaf_tokens = self.analyze_query_tokens(&text[leaf.span.clone()]);
            let (_, selected) = Self::resolve_leaf(&leaf_tokens);
            for (ix, mut token) in leaf_tokens.into_iter().enumerate() {
                token.span = leaf.span.start + token.span.start..leaf.span.start + token.span.end;
                tokens.push(MatchopToken {
                    token,
                    parent: leaf.parent,
                    weight: leaf.weight,
                    used: leaf.used && selected == Some(ix),
                });
            }
        }
        Ok(MatchopAnalysis {
            node: parsed.node,
            operators: parsed.operators,
            tokens,
        })
    }

    /// Tokenize and stem text without vocabulary insertion (thread-safe).
    ///
    /// Returns a list of (stemmed_token, tf) pairs, in order of first
    /// occurrence: the vocabulary, which assigns term ids in insertion
    /// order, is then the same from one run to the next (a hash map's
    /// iteration order differs between processes). This can be called
    /// from multiple threads since it only reads the stemmer and stop words.
    pub fn tokenize_and_stem(&self, text: &str) -> Vec<(String, f32)> {
        let tokens = self.tokenize(text);
        let mut terms: Vec<(String, f32)> = Vec::new();
        let mut index: HashMap<String, usize> = HashMap::new();
        for token in &tokens {
            let stemmed = self.stemmer.stem(token);
            if self.is_post_stem_stop_word(&stemmed) {
                continue;
            }
            match index.get(&stemmed) {
                Some(&ix) => terms[ix].1 += 1.0,
                None => {
                    index.insert(stemmed.clone(), terms.len());
                    terms.push((stemmed, 1.0));
                }
            }
        }
        terms
    }

    /// Thread-safe, position-preserving variant of [`Self::tokenize_and_stem`]
    /// (no vocabulary insertion), for the parallel batch path
    /// ([`crate::bow::BOWIndexBuilder::add_texts_batch`]) when positions
    /// are enabled.
    ///
    /// Returns a list of `(stemmed_token, positions)` pairs.
    pub fn tokenize_and_stem_positional(&self, text: &str) -> Vec<(String, Vec<u32>)> {
        let tokens = self.tokenize_indexed(text);
        let gaps = self.config.position_gaps;
        let mut terms: Vec<(String, Vec<u32>)> = Vec::new();
        let mut index: HashMap<String, usize> = HashMap::new();
        let mut kept = 0u32;
        for (token, pos) in tokens {
            let stemmed = self.stemmer.stem(&token);
            if self.is_post_stem_stop_word(&stemmed) {
                continue;
            }
            // Without gaps, a token's position is its rank among the kept
            // tokens (Terrier's block ids), not in the raw token stream.
            let pos = if gaps { pos } else { kept };
            kept += 1;
            match index.get(&stemmed) {
                Some(&ix) => terms[ix].1.push(pos),
                None => {
                    index.insert(stemmed.clone(), terms.len());
                    terms.push((stemmed, vec![pos]));
                }
            }
        }
        terms
    }

    /// Get a reference to the vocabulary.
    pub fn vocab(&self) -> &Vocabulary {
        &self.vocab
    }

    /// Get a mutable reference to the vocabulary.
    pub fn vocab_mut(&mut self) -> &mut Vocabulary {
        &mut self.vocab
    }

    /// Save the vocabulary and analyzer config to the given directory.
    pub fn save(&self, dir: &Path) -> std::io::Result<()> {
        self.vocab.save(&dir.join("vocab"))?;
        let config_file = std::fs::File::options()
            .write(true)
            .create(true)
            .truncate(true)
            .open(dir.join("analyzer.cbor"))?;
        ciborium::ser::into_writer(&self.config, config_file)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))
    }

    /// Save only the vocabulary (backward compatible).
    pub fn save_vocab(&self, dir: &Path) -> std::io::Result<()> {
        self.save(dir)
    }

    /// Check if analyzer files exist in a directory.
    pub fn exists(dir: &Path) -> bool {
        dir.join("vocab.fst").exists()
    }

    /// Copy analyzer files from source to destination directory.
    pub fn copy_files(src_dir: &Path, dst_dir: &Path) -> std::io::Result<()> {
        for filename in &["vocab.fst", "analyzer.cbor"] {
            let src = src_dir.join(filename);
            let dst = dst_dir.join(filename);
            if src.exists() {
                crate::utils::fs::link_or_copy(&src, &dst)?;
            }
        }
        Ok(())
    }

    /// Load vocabulary from `vocab.cbor` in the given directory, with a stemmer.
    pub fn load(dir: &Path, stemmer: Box<dyn Stemmer>) -> std::io::Result<Self> {
        let vocab = Vocabulary::load(&dir.join("vocab"))?;
        let config = Self::load_config(dir);
        Ok(Self {
            vocab,
            stemmer,
            stop_words: HashSet::new(),
            stemmed_stop_words: HashSet::new(),
            // `Both`, not `config.stop_words_filter_mode`: this constructor
            // takes no stop words at all, so the mode is moot here; kept
            // consistent with `with_stop_words`'s default below.
            filter_mode: StopWordFilterMode::Both,
            // Empty here too -- set from `config.query_stop_words_list` by
            // the caller afterward (`PyTextAnalyzer::from_index`), same as
            // `filter_mode` above.
            query_stop_words: HashSet::new(),
            active_tokenizer: config.effective_tokenizer(),
            lucene: super::lucene::LuceneChain::from_config(&config)?,
            icu: icu_segmenter_for(config.effective_tokenizer())?,
            config,
        })
    }

    /// Load vocabulary with stop words.
    pub fn load_with_stop_words(
        dir: &Path,
        stemmer: Box<dyn Stemmer>,
        stop_words: &[&str],
    ) -> std::io::Result<Self> {
        let vocab = Vocabulary::load(&dir.join("vocab"))?;
        let config = Self::load_config(dir);
        let stemmed_stop_words = stem_stop_words(stemmer.as_ref(), stop_words);
        Ok(Self {
            vocab,
            stemmer,
            stop_words: stop_words.iter().map(|s| s.to_string()).collect(),
            stemmed_stop_words,
            // `Both`, not `config.stop_words_filter_mode`: `stop_words` here
            // is an explicit caller-supplied list (this constructor has no
            // way to know whether it matches a named family), so it gets
            // the same safe, conservative default as any other custom list
            // -- see `StopWordFilterMode::Both`. Callers that DO have a
            // config-derived mode to apply (`PyTextAnalyzer::from_index`)
            // set it explicitly afterward via `set_stop_words_filter_mode`.
            filter_mode: StopWordFilterMode::Both,
            query_stop_words: HashSet::new(),
            active_tokenizer: config.effective_tokenizer(),
            lucene: super::lucene::LuceneChain::from_config(&config)?,
            icu: icu_segmenter_for(config.effective_tokenizer())?,
            config,
        })
    }

    /// Load the analyzer config, or `None` if the index has none (i.e. was
    /// built without a text analyzer).
    pub fn try_load_config(dir: &Path) -> Option<AnalyzerConfig> {
        Self::try_load_config_from(&crate::storage::DirFiles::new(dir))
    }

    /// Load the analyzer config from an index's files, `None` if there is
    /// no (readable) `analyzer.cbor`.
    pub fn try_load_config_from(files: &dyn crate::storage::IndexFiles) -> Option<AnalyzerConfig> {
        AnalyzerConfig::try_load_from(files)
    }

    /// Load analyzer config if available, otherwise return default.
    pub fn load_config(dir: &Path) -> AnalyzerConfig {
        Self::load_config_from(&crate::storage::DirFiles::new(dir))
    }

    /// Load analyzer config from an index's files, or return default.
    pub fn load_config_from(files: &dyn crate::storage::IndexFiles) -> AnalyzerConfig {
        AnalyzerConfig::try_load_from(files).unwrap_or_default()
    }
}

#[cfg(all(test, feature = "analysis"))]
mod tests {
    use super::*;
    use crate::vocab::stemmer::NoStemmer;

    /// Term ids follow the order of first occurrence in the text, so that
    /// two builds of the same collection share their vocabulary (it was the
    /// iteration order of a hash map, which differs between processes)
    #[test]
    fn test_term_ids_follow_first_occurrence() {
        let words: Vec<String> = (0..40).map(|i| format!("w{}x", 39 - i)).collect();
        let text = format!("{} {}", words.join(" "), words[..5].join(" "));
        let expected: Vec<(String, f32)> = words
            .iter()
            .enumerate()
            .map(|(i, w)| (w.clone(), if i < 5 { 2.0 } else { 1.0 }))
            .collect();

        let mut analyzer = TextAnalyzer::new(Box::new(NoStemmer));
        assert_eq!(analyzer.tokenize_and_stem(&text), expected);
        let positional: Vec<String> = analyzer
            .tokenize_and_stem_positional(&text)
            .into_iter()
            .map(|(t, _)| t)
            .collect();
        assert_eq!(positional, words);

        let (terms, values) = analyzer.analyze_doc(&text);
        assert_eq!(terms, (0..40).collect::<Vec<TermIndex>>());
        assert_eq!(values[..6], [2.0, 2.0, 2.0, 2.0, 2.0, 1.0]);
        for (i, w) in words.iter().enumerate() {
            assert_eq!(analyzer.vocab().get(w), Some(i as TermIndex));
        }
    }

    /// Every token is reported with its original bytes, and counting the
    /// known terms gives `analyze_query`
    #[test]
    fn test_analyze_query_tokens() {
        let mut analyzer = TextAnalyzer::with_stop_words(
            Box::new(crate::vocab::stemmer::PorterStemmer::new()),
            &["the"],
        );
        analyzer.set_tokenizer(Tokenizer::LuceneEnglish).unwrap();
        analyzer.analyze_doc("boil eggs king");
        analyzer.set_query_stop_words(&["king"]);

        let check = |text: &str, expected: &[(&str, &str, Resolved)]| {
            let tokens = analyzer.analyze_query_tokens(text);
            let got: Vec<_> = tokens
                .iter()
                .map(|t| (&text[t.span.clone()], t.term.as_str(), t.resolved))
                .collect();
            assert_eq!(got, expected);
            let mut counts = HashMap::new();
            for t in &tokens {
                if let Resolved::Term(ix) = t.resolved {
                    *counts.entry(ix).or_insert(0.0) += 1.0;
                }
            }
            assert_eq!(counts, analyzer.analyze_query(text));
        };
        check("", &[]);
        check(
            // The lowercase of "İ" is longer
            "İé Boiling-EGG's the egg.boil King’s egg",
            &[
                ("İé", "i\u{307}é", Resolved::Unknown),
                ("Boiling", "boil", Resolved::Term(0)),
                ("EGG's", "egg", Resolved::Term(1)),
                ("the", "the", Resolved::Stopword),
                ("egg.boil", "egg.boil", Resolved::Unknown),
                ("King’s", "king", Resolved::Stopword),
                ("egg", "egg", Resolved::Term(1)),
            ],
        );
    }

    /// PISA tokens have the bytes of the whole match, even truncated
    #[test]
    fn test_pisa_spans() {
        let text = "é don't U.S.A. x";
        let got: Vec<_> = pisa_tokenize(text)
            .into_iter()
            .map(|t| (t.text, &text[t.span]))
            .collect();
        let expected = [("don", "don't"), ("usa", "U.S.A."), ("x", "x")];
        assert_eq!(got, expected.map(|(t, s)| (t.to_string(), s)));
    }

    /// Only the first known term of a matchop word is searched
    #[test]
    fn test_analyze_matchop() {
        let mut analyzer = TextAnalyzer::with_stop_words(Box::new(NoStemmer), &["the"]);
        analyzer.analyze_doc("boil egg");
        let text = "é #combine:0=2(the-zork-boil-egg #1(egg zork))";
        let analysis = analyzer.analyze_matchop(text).unwrap();
        assert_eq!(
            analysis.node,
            QueryNode::Combine {
                children: vec![(
                    2.0,
                    QueryNode::Term {
                        term: 0,
                        weight: 1.0
                    }
                )]
            }
        );
        let got: Vec<_> = analysis
            .tokens
            .iter()
            .map(|t| (&text[t.token.span.clone()], t.parent, t.weight, t.used))
            .collect();
        assert_eq!(
            got,
            [
                ("é", None, 1.0, false),
                ("the", Some(0), 2.0, false),
                ("zork", Some(0), 2.0, false),
                ("boil", Some(0), 2.0, true),
                ("egg", Some(0), 2.0, false),
                ("egg", Some(1), 1.0, false),
                ("zork", Some(1), 1.0, false),
            ]
        );
    }

    #[test]
    fn test_analyze_doc() {
        let mut analyzer = TextAnalyzer::new(Box::new(crate::vocab::stemmer::NoStemmer));
        let (terms, values) = analyzer.analyze_doc("the quick brown fox the quick");

        // Should have 4 unique terms
        assert_eq!(terms.len(), 4);
        assert_eq!(values.len(), 4);

        // "the" and "quick" should have tf=2
        let the_idx = analyzer.vocab().get("the").unwrap();
        let quick_idx = analyzer.vocab().get("quick").unwrap();
        let pos_the = terms.iter().position(|&t| t == the_idx).unwrap();
        let pos_quick = terms.iter().position(|&t| t == quick_idx).unwrap();
        assert_eq!(values[pos_the], 2.0);
        assert_eq!(values[pos_quick], 2.0);
    }

    #[test]
    fn test_possessive_filter() {
        let mut analyzer = TextAnalyzer::new(Box::new(crate::vocab::stemmer::NoStemmer));
        analyzer.set_english_possessive_filter(true);
        let tokens = analyzer.tokenize("king's castle children's books it's fine");
        assert!(tokens.contains(&"king".to_string()));
        assert!(tokens.contains(&"castle".to_string()));
        assert!(tokens.contains(&"children".to_string()));
        assert!(tokens.contains(&"it".to_string()));
        assert!(!tokens.iter().any(|t| t.contains("'s")));
    }

    #[test]
    fn test_pisa_tokenizer_truncates_any_apostrophe() {
        let mut analyzer = TextAnalyzer::new(Box::new(crate::vocab::stemmer::NoStemmer));
        analyzer.set_tokenizer(Tokenizer::PisaEnglish).unwrap();
        let tokens =
            analyzer.tokenize("don't worry king's castle it's fine O'Brien's book y'all wasn't");
        // Truncated at the FIRST apostrophe, unlike Lucene's trailing-'s-only rule.
        assert!(tokens.contains(&"don".to_string()), "{:?}", tokens);
        assert!(tokens.contains(&"king".to_string()), "{:?}", tokens);
        assert!(tokens.contains(&"it".to_string()), "{:?}", tokens);
        assert!(tokens.contains(&"o".to_string()), "{:?}", tokens);
        assert!(tokens.contains(&"y".to_string()), "{:?}", tokens);
        assert!(tokens.contains(&"wasn".to_string()), "{:?}", tokens);
        assert!(!tokens.iter().any(|t| t.contains('\'')));
    }

    #[test]
    fn test_pisa_tokenizer_leaves_bare_apostrophe_alone() {
        // No letters after the apostrophe (or no apostrophe at all): nothing
        // to truncate, unlike a real `'s`/contraction suffix.
        let mut analyzer = TextAnalyzer::new(Box::new(crate::vocab::stemmer::NoStemmer));
        analyzer.set_tokenizer(Tokenizer::PisaEnglish).unwrap();
        let tokens = analyzer.tokenize("plain word");
        assert_eq!(
            tokens,
            vec!["plain".to_string(), "word".to_string()],
            "no apostrophes: PisaEnglish must behave like Standard"
        );
    }

    #[test]
    fn test_pisa_tokenizer_splits_numbers_at_periods() {
        // PISA's Term type is [a-zA-Z0-9]+ -- a period is never part of a
        // number, unlike UAX#29 (which keeps "3.14" as one token).
        let mut analyzer = TextAnalyzer::new(Box::new(crate::vocab::stemmer::NoStemmer));
        analyzer.set_tokenizer(Tokenizer::PisaEnglish).unwrap();
        let tokens = analyzer.tokenize("price is 3.14 dollars");
        assert_eq!(
            tokens,
            vec![
                "price".to_string(),
                "is".to_string(),
                "3".to_string(),
                "14".to_string(),
                "dollars".to_string()
            ]
        );
    }

    #[test]
    fn test_pisa_tokenizer_collapses_abbreviations() {
        // Abbreviature: ([a-zA-Z]+\.){2,} -- periods stripped, one token.
        let mut analyzer = TextAnalyzer::new(Box::new(crate::vocab::stemmer::NoStemmer));
        analyzer.set_tokenizer(Tokenizer::PisaEnglish).unwrap();
        let tokens = analyzer.tokenize("U.S.A. is a country");
        assert!(tokens.contains(&"usa".to_string()), "{:?}", tokens);
        assert!(!tokens.iter().any(|t| t.contains('.')));
    }

    /// Regression fixture verified against a real PISA build: each input
    /// line was run through PISA's actual `EnglishTokenStream`
    /// (`tools/pisa_tok_dump.cpp`, a 15-line driver linked directly against
    /// PISA's `tokenizer.hpp` -- no indexing involved) on x86_64 Linux, and
    /// the (lowercased -- `EnglishTokenStream` itself doesn't lowercase;
    /// see [`pisa_tokenize`]) output transcribed below. Covers apostrophes
    /// (including doubled/leading/trailing/mid-word), numbers-with-periods,
    /// abbreviations (including a single group, which must NOT collapse),
    /// hyphens, and non-ASCII text (PISA's lexer is ASCII-only).
    #[test]
    fn test_pisa_tokenizer_matches_real_pisa_fixtures() {
        let cases: &[(&str, &[&str])] = &[
            ("don't worry", &["don", "worry"]),
            ("it's a it's", &["it", "a", "it"]),
            ("king's castle", &["king", "castle"]),
            ("O'Brien's book", &["o", "s", "book"]),
            ("y'all come back", &["y", "come", "back"]),
            ("wasn't ready", &["wasn", "ready"]),
            ("dogs' bones", &["dogs", "bones"]),
            (
                "price is 3.14 dollars",
                &["price", "is", "3", "14", "dollars"],
            ),
            ("U.S.A. is here", &["usa", "is", "here"]),
            ("e.g. this i.e. that", &["eg", "this", "ie", "that"]),
            (
                "IP is 192.168.1.1 today",
                &["ip", "is", "192", "168", "1", "1", "today"],
            ),
            ("Mr. Smith", &["mr", "smith"]),
            (
                "co-operation and e-mail",
                &["co", "operation", "and", "e", "mail"],
            ),
            ("cafe and naive", &["cafe", "and", "naive"]),
            ("NASA and iPhone", &["nasa", "and", "iphone"]),
            (
                "caf\u{e9} and na\u{ef}ve M\u{fc}ller",
                &["caf", "and", "na", "ve", "m", "ller"],
            ),
            ("U.N.C.L.E. agent", &["uncle", "agent"]),
            ("3.14.15 pie", &["3", "14", "15", "pie"]),
            ("test'", &["test"]),
            ("'tis the season", &["tis", "the", "season"]),
            ("hello---world", &["hello", "world"]),
            ("test123 456test", &["test123", "456test"]),
            ("don''t", &["don", "t"]),
            ("a.b.c.d", &["abc", "d"]),
            ("U.S versus U.S.A", &["u", "s", "versus", "us", "a"]),
            ("single", &["single"]),
            ("a. b. c", &["a", "b", "c"]),
            ("X.Y", &["x", "y"]),
        ];

        let mut analyzer = TextAnalyzer::new(Box::new(crate::vocab::stemmer::NoStemmer));
        analyzer.set_tokenizer(Tokenizer::PisaEnglish).unwrap();
        for &(input, expected) in cases {
            let tokens = analyzer.tokenize(input);
            assert_eq!(
                tokens, expected,
                "input {:?}: got {:?}, expected {:?}",
                input, tokens, expected
            );
        }
    }

    #[test]
    fn test_possessive_filter_curly_apostrophe() {
        let mut analyzer = TextAnalyzer::new(Box::new(crate::vocab::stemmer::NoStemmer));
        analyzer.set_english_possessive_filter(true);
        // U+2019 RIGHT SINGLE QUOTATION MARK (curly apostrophe)
        let tokens = analyzer.tokenize("Canada\u{2019}s Tower children\u{2019}s books");
        assert!(
            tokens.contains(&"canada".to_string()),
            "Should strip curly apostrophe possessive: got {:?}",
            tokens
        );
        assert!(tokens.contains(&"children".to_string()));
        assert!(tokens.contains(&"tower".to_string()));
    }

    #[test]
    fn test_apostrophe_in_words() {
        let mut analyzer = TextAnalyzer::new(Box::new(crate::vocab::stemmer::NoStemmer));
        let tokens = analyzer.tokenize("don't worry O'Brien");
        // Apostrophes within words are kept
        assert!(tokens.contains(&"don't".to_string()));
        assert!(tokens.contains(&"o'brien".to_string()));
    }

    #[test]
    fn test_periods_in_numbers() {
        let analyzer = TextAnalyzer::new(Box::new(crate::vocab::stemmer::NoStemmer));
        let tokens = analyzer.tokenize("price is 3.14 dollars U.S.A.");
        assert!(tokens.contains(&"3.14".to_string()));
        assert!(tokens.contains(&"u.s.a".to_string()));
    }

    #[test]
    fn test_stop_word_survives_inflection_then_stem() {
        // "whats" (no apostrophe -- common informal spelling) isn't an exact
        // match for the raw stop word "what", so it survives the pre-stem
        // filter -- but Snowball/Porter2 stems it right back down to "what",
        // which must then be caught by the post-stem check, not silently
        // re-admitted into the vocabulary.
        use crate::vocab::stemmer::SnowballStemmer;
        let stemmer = SnowballStemmer::new("english").unwrap();
        let mut analyzer = TextAnalyzer::with_stop_words(Box::new(stemmer), &["what", "is", "the"]);

        let (terms, _) = analyzer.analyze_doc("whats next for the show");
        assert!(
            analyzer.vocab().get("what").is_none(),
            "'whats' must not stem back into the stop word 'what': vocab = {:?}",
            terms
        );

        // Query-side must reject it too, even against an index that (before
        // this fix) already has "what" polluted into its vocabulary.
        let query = analyzer.analyze_query("what");
        assert!(
            query.is_empty(),
            "querying a stop word must return no terms"
        );
    }

    #[test]
    fn test_analyze_query_no_growth() {
        let mut analyzer = TextAnalyzer::new(Box::new(crate::vocab::stemmer::NoStemmer));
        let _ = analyzer.analyze_doc("hello world");
        let vocab_size_before = analyzer.vocab().len();

        let query = analyzer.analyze_query("hello unknown");
        // Vocabulary should not grow
        assert_eq!(analyzer.vocab().len(), vocab_size_before);
        // Only "hello" should be in the query
        assert_eq!(query.len(), 1);
        let hello_idx = analyzer.vocab().get("hello").unwrap();
        assert!(query.contains_key(&hello_idx));
    }
}

#[cfg(all(test, feature = "analysis"))]
mod stop_word_filter_mode_tests {
    use super::*;
    use crate::vocab::stemmer::{SnowballStemmer, Stemmer};

    /// A toy stemmer with a fully controlled, non-linguistic mapping, so
    /// [`terrier_mode_checks_raw_list_not_stemmed_copy`] doesn't depend on
    /// finding a real English word with the right accidental stemming
    /// quirk.
    struct ToyStemmer;
    impl Stemmer for ToyStemmer {
        fn stem(&self, word: &str) -> String {
            match word {
                // "wolf" (the stop word itself) does NOT stem to itself --
                // this is the "stopword's own stem differs from itself"
                // setup the test needs.
                "wolf" => "wolv".to_string(),
                // A distinct token that stems to the *raw* stop word text.
                "wolves" => "wolf".to_string(),
                other => other.to_string(),
            }
        }
    }

    /// Lucene family (`PreStem` mode): a token whose raw form is NOT a
    /// stop word but whose STEM collides with one must be KEPT. This is a
    /// real, intentional reversal of `dcc4b20`'s effect for this family --
    /// the post-stem check must not run at all for Lucene.
    #[test]
    fn lucene_mode_keeps_stem_collision() {
        let stemmer = SnowballStemmer::new("english").unwrap();
        assert_eq!(stemmer.stem("whats"), "what", "test assumption");

        let mut analyzer = TextAnalyzer::with_stop_words(Box::new(stemmer), &["what", "is", "the"]);
        analyzer.set_stop_words_filter_mode(StopWordFilterMode::PreStem);

        let _ = analyzer.analyze_doc("whats next for the show");
        assert!(
            analyzer.vocab().get("what").is_some(),
            "Lucene mode must keep 'whats' -> 'what': it isn't a raw stop \
             word, and the post-stem check must not run for this family"
        );

        // Query side must match: a stemmed collision is a real, queryable
        // vocabulary term under this family.
        let query = analyzer.analyze_query("whats");
        assert!(
            !query.is_empty(),
            "querying 'whats' must find the term kept under Lucene mode"
        );
    }

    /// `PostStem` mode (PISA's native CLI behavior, not a preset default):
    /// the identical case IS removed -- the post-stem check (against the
    /// raw list) catches it.
    #[test]
    fn terrier_mode_removes_stem_collision() {
        let stemmer = SnowballStemmer::new("english").unwrap();
        assert_eq!(stemmer.stem("whats"), "what", "test assumption");

        let mut analyzer = TextAnalyzer::with_stop_words(Box::new(stemmer), &["what", "is", "the"]);
        analyzer.set_stop_words_filter_mode(StopWordFilterMode::PostStem);

        let (terms, _) = analyzer.analyze_doc("whats next for the show");
        assert!(
            analyzer.vocab().get("what").is_none(),
            "Terrier mode must drop 'whats' -> 'what': vocab = {:?}",
            terms
        );

        let query = analyzer.analyze_query("what");
        assert!(
            query.is_empty(),
            "querying a stop word must return no terms under Terrier mode"
        );
    }

    /// `PostStem` mode's check must compare against the RAW stop word set,
    /// not a separately pre-stemmed copy (the old `stemmed_stop_words`
    /// behavior) -- this is what distinguishes the fix.
    /// Uses [`ToyStemmer`] so the stop word's own stem deliberately differs
    /// from itself: "wolf" (raw stop word) stems to "wolv", while the
    /// document token "wolves" stems to "wolf" (the literal raw stop word
    /// text, not its stemmed form "wolv").
    #[test]
    fn terrier_mode_checks_raw_list_not_stemmed_copy() {
        let mut analyzer = TextAnalyzer::with_stop_words(Box::new(ToyStemmer), &["wolf"]);
        analyzer.set_stop_words_filter_mode(StopWordFilterMode::PostStem);

        let (terms, _) = analyzer.analyze_doc("wolves howl at night");
        assert!(
            analyzer.vocab().get("wolf").is_none(),
            "'wolves' stems to the raw stop word 'wolf' and must be \
             dropped under Terrier mode: vocab = {:?}",
            terms
        );
        // Sanity check this isn't accidentally passing some other way: the
        // stemmed value "wolv" (which the old `stemmed_stop_words` set
        // would have held) is not itself queryable as a stop word, proving
        // the check ran against "wolf" (raw), not "wolv" (stemmed copy).
        assert!(
            analyzer.vocab().get("wolv").is_none(),
            "no document token stems to 'wolv', so it should never enter \
             the vocabulary either way: vocab = {:?}",
            terms
        );
    }

    /// A custom (non-family) stop word list must keep today's existing
    /// behavior: both the pre-stem and post-stem checks apply. Regression
    /// test for the default `StopWordFilterMode::Both` (see also
    /// `test_stop_word_survives_inflection_then_stem` above, which covers
    /// the same guarantee via the plain, mode-agnostic constructor).
    #[test]
    fn custom_list_keeps_both_checks_by_default() {
        let stemmer = SnowballStemmer::new("english").unwrap();
        let analyzer = TextAnalyzer::with_stop_words(Box::new(stemmer), &["what", "is", "the"]);
        assert_eq!(
            analyzer.filter_mode,
            StopWordFilterMode::Both,
            "a custom list with no declared family must default to Both"
        );

        let mut analyzer = analyzer;
        let (terms, _) = analyzer.analyze_doc("whats next for the show");
        assert!(
            analyzer.vocab().get("what").is_none(),
            "custom list (Both mode) must still catch the stemmed \
             collision, unchanged from before this fix: vocab = {:?}",
            terms
        );
    }
}

#[cfg(all(test, feature = "analysis"))]
mod tokenizer_compat_tests {
    use super::*;

    #[test]
    fn old_config_without_tokenizer_field_falls_back_to_bool() {
        // Simulates an `analyzer.cbor` written before `tokenizer` existed:
        // no `tokenizer` key at all, only the legacy bool.
        #[derive(Serialize)]
        struct OldAnalyzerConfig {
            stemmer: String,
            language: String,
            stop_words: bool,
            english_possessive_filter: bool,
        }
        let old = OldAnalyzerConfig {
            stemmer: "porter".to_string(),
            language: "english".to_string(),
            stop_words: true,
            english_possessive_filter: true,
        };
        let mut bytes = Vec::new();
        ciborium::ser::into_writer(&old, &mut bytes).unwrap();
        let config: AnalyzerConfig = ciborium::de::from_reader(bytes.as_slice()).unwrap();

        assert!(config.stop_words_list.is_empty());
        assert_eq!(config.tokenizer, Tokenizer::Standard);
        assert_eq!(config.effective_tokenizer(), Tokenizer::LuceneEnglish);
    }
}

#[cfg(all(test, feature = "analysis"))]
mod stop_words_family_compat_tests {
    use super::*;

    #[test]
    fn old_config_without_family_field_deserializes_as_none() {
        // Simulates an `analyzer.cbor` written before `stop_words_family`
        // existed (but after `stop_words_list` did): no `stop_words_family`
        // key at all. Must still deserialize -- reload falls back to
        // Lucene only via `stop_words`, which this pre-family format could
        // only ever have set from the Lucene list (see
        // `PyTextAnalyzer::from_index` in src/py/mod.rs).
        #[derive(Serialize)]
        struct PreFamilyAnalyzerConfig {
            stemmer: String,
            language: String,
            stop_words: bool,
            stop_words_list: Vec<String>,
            english_possessive_filter: bool,
            tokenizer: Tokenizer,
        }
        let old = PreFamilyAnalyzerConfig {
            stemmer: "porter".to_string(),
            language: "english".to_string(),
            stop_words: true,
            stop_words_list: vec!["the".to_string(), "is".to_string()],
            english_possessive_filter: false,
            tokenizer: Tokenizer::Standard,
        };
        let mut bytes = Vec::new();
        ciborium::ser::into_writer(&old, &mut bytes).unwrap();
        let config: AnalyzerConfig = ciborium::de::from_reader(bytes.as_slice()).unwrap();

        assert_eq!(config.stop_words_family, None);
        assert_eq!(config.stop_words_list, vec!["the", "is"]);
        // Also predates `stop_words_filter_mode` -- must default to `Both`,
        // the pre-existing "check both" behavior.
        assert_eq!(config.stop_words_filter_mode, StopWordFilterMode::Both);
    }

    #[test]
    fn old_config_without_filter_mode_field_deserializes_as_both() {
        // Simulates an `analyzer.cbor` written after `stop_words_family`
        // existed but before `stop_words_filter_mode` did -- the exact
        // format on-disk indices built with the "lucene"/"terrier" presets
        // have today. It must deserialize with `stop_words_filter_mode ==
        // Both`, so those existing indices keep reproducing the results
        // they were actually built with instead of silently switching to
        // the new pre-stem-only / post-stem-only behavior.
        #[derive(Serialize)]
        struct PreFilterModeAnalyzerConfig {
            stemmer: String,
            language: String,
            stop_words: bool,
            stop_words_list: Vec<String>,
            stop_words_family: Option<String>,
            english_possessive_filter: bool,
            tokenizer: Tokenizer,
        }
        let old = PreFilterModeAnalyzerConfig {
            stemmer: "snowball".to_string(),
            language: "english".to_string(),
            stop_words: true,
            stop_words_list: vec!["what".to_string(), "is".to_string(), "the".to_string()],
            stop_words_family: Some("lucene".to_string()),
            english_possessive_filter: true,
            tokenizer: Tokenizer::LuceneEnglish,
        };
        let mut bytes = Vec::new();
        ciborium::ser::into_writer(&old, &mut bytes).unwrap();
        let config: AnalyzerConfig = ciborium::de::from_reader(bytes.as_slice()).unwrap();

        assert_eq!(config.stop_words_family.as_deref(), Some("lucene"));
        assert_eq!(config.stop_words_filter_mode, StopWordFilterMode::Both);
    }

    #[test]
    fn family_round_trips_through_serialization() {
        let mut config = AnalyzerConfig::default();
        config.stop_words = true;
        config.stop_words_list = vec!["a".to_string()];
        config.stop_words_family = Some("terrier".to_string());

        let mut bytes = Vec::new();
        ciborium::ser::into_writer(&config, &mut bytes).unwrap();
        let reloaded: AnalyzerConfig = ciborium::de::from_reader(bytes.as_slice()).unwrap();

        assert_eq!(reloaded.stop_words_family.as_deref(), Some("terrier"));
    }

    fn icu_analyzer() -> TextAnalyzer {
        let mut analyzer = TextAnalyzer::new(Box::new(crate::vocab::stemmer::NoStemmer));
        analyzer.set_tokenizer(Tokenizer::Icu).unwrap();
        analyzer
    }

    #[test]
    fn test_icu_segments_unspaced_scripts() {
        let analyzer = icu_analyzer();
        assert_eq!(
            analyzer.tokenize("北京是中国的首都"),
            ["北京", "是", "中国", "的", "首都"]
        );
        assert_eq!(
            analyzer.tokenize("東京は日本の首都です"),
            ["東京", "は", "日本", "の", "首都", "です"]
        );
        assert_eq!(
            analyzer.tokenize("ประเทศไทยมีเมืองหลวง"),
            ["ประเทศไทย", "มี", "เมือง", "หลวง"]
        );
    }

    #[test]
    fn test_icu_matches_standard_on_spaced_scripts() {
        let icu = icu_analyzer();
        let standard = TextAnalyzer::new(Box::new(crate::vocab::stemmer::NoStemmer));
        for text in [
            "The Quick brown-fox, 42 times!",
            "मैं स्कूल जा रहा हूँ",
            "서울은 한국의 수도입니다",
            "ذهب الأولاد إلى المدارس",
        ] {
            assert_eq!(icu.tokenize(text), standard.tokenize(text), "{}", text);
        }
        // Mixed scripts
        assert_eq!(icu.tokenize("Hello 北京 World"), ["hello", "北京", "world"]);
    }

    #[test]
    fn test_default_tokenizer_for_language() {
        assert_eq!(
            Tokenizer::default_for_language("en"),
            Tokenizer::LuceneEnglish
        );
        assert_eq!(Tokenizer::default_for_language("zh"), Tokenizer::Icu);
        assert_eq!(Tokenizer::default_for_language("thai"), Tokenizer::Icu);
        assert_eq!(Tokenizer::default_for_language("hi"), Tokenizer::Standard);
        assert_eq!("icu".parse::<Tokenizer>().unwrap(), Tokenizer::Icu);
        assert_eq!(
            "lucene_english".parse::<Tokenizer>().unwrap(),
            Tokenizer::LuceneEnglish
        );
        assert!("nope".parse::<Tokenizer>().is_err());
    }

    #[test]
    fn test_icu_config_roundtrip() {
        let config = AnalyzerConfig {
            tokenizer: Tokenizer::Icu,
            ..AnalyzerConfig::default()
        };
        let mut bytes = Vec::new();
        ciborium::ser::into_writer(&config, &mut bytes).unwrap();
        let reloaded: AnalyzerConfig = ciborium::de::from_reader(bytes.as_slice()).unwrap();
        assert_eq!(reloaded.effective_tokenizer(), Tokenizer::Icu);
    }
}
