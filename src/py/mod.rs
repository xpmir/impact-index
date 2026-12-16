use log::debug;
use pyo3::PyClassInitializer;
use pyo3::{
    pyclass, pymethods, pymodule,
    types::{
        PyAnyMethods, PyBytes, PyBytesMethods, PyDict, PyDictMethods, PyModule, PyModuleMethods,
    },
    Bound, Py, PyAny, PyRef, PyResult, Python,
};

use rayon::prelude::*;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Arc;
use tokio::sync::Mutex;
use tokio::task;

use crate::bow::BOWIndexBuilder;
use crate::builder::BuilderOptions;
use crate::compress;
use crate::compress::docid::{BitPackingCompressor, EliasFanoCompressor, PForCompressor};
use crate::compress::CompressionTransform;
use crate::docmeta::DocMetadata;
use crate::docstore;
use crate::scoring::bm25::{BM25Scoring, Bm25IdfVariant};
use crate::scoring::ScoredIndex;
use crate::transforms::split::SplitIndexTransform;
use crate::vocab::analyzer::{QueryToken, TextAnalyzer};
use crate::vocab::stemmer::{PorterStemmer, SnowballStemmer};

use bmp::index::posting_list::PostingListIterator;
use bmp::query::MAX_TERM_WEIGHT;
use bmp::search::b_search_verbose;

use crate::base::load_index;
use crate::base::{DocId, ImpactValue, PostingValue, TermIndex};
use crate::compress::impact::{QuantizationRange, QuantizerParams};
use crate::index::SparseIndex;
use crate::query::{self, Operator, QueryError, QueryNode, Resolved};
use crate::search::filter::{DocBitSet, DocSetFilter};
use crate::search::maxscore::{search_maxscore, search_maxscore_filtered, MaxScoreOptions};
use crate::search::segments::{segment_size, Segment, SegmentAlgorithm, SegmentedSearch};
use crate::search::wand::search_wand_filtered;
use crate::transforms::IndexTransform;
use crate::{
    base::TermImpactIterator, builder::Indexer as SparseIndexer, search::wand::search_wand,
};

use numpy::{PyArray1, PyArrayMethods};
#[cfg(feature = "stub-gen")]
use pyo3_stub_gen::derive::*;

/// Type alias for search functions
type SearchFn = fn(
    index: &dyn SparseIndex,
    query: &HashMap<TermIndex, ImpactValue>,
    top_k: usize,
) -> Vec<crate::search::ScoredDocument>;

// ---------------------------------------------------------------------
// Structured queries (src/query.rs bindings)
// ---------------------------------------------------------------------

/// Maps a [`QueryError`] to a `PyValueError` carrying the Rust message
/// (`PositionsNotAvailable`/`Parse` are already actionable; `EmptyQuery`
/// should never reach a caller here since `search_wand_query`/
/// `search_maxscore_query` already turn it into an empty result set, but is
/// mapped defensively for direct callers of `evaluate`).
fn map_query_error(e: QueryError) -> pyo3::PyErr {
    pyo3::exceptions::PyValueError::new_err(e.to_string())
}

/// The underlying (raw, unscored) index to load a `TextAnalyzer` from for
/// matchop token resolution: `index` itself, or -- when `index` is a
/// `ScoredIndex` -- its wrapped raw index (a `ScoredIndex` never has its own
/// source path).
fn source_path_for_resolver(index: &dyn SparseIndex) -> Option<&Path> {
    if let Some(scored) = index.as_any().downcast_ref::<ScoredIndex>() {
        scored.inner_index().source_path()
    } else {
        index.source_path()
    }
}

/// Loads the `TextAnalyzer` used to resolve matchop query tokens to term
/// ids, from `index`'s (or its inner index's) source directory.
///
/// Cached process-wide: loading reads the whole vocabulary, which would
/// otherwise dominate the cost of every matchop query string. The cache key
/// includes the analyzer files' modification time and size, so an index
/// rebuilt in place is reloaded.
fn load_matchop_analyzer(index: &dyn SparseIndex) -> PyResult<Arc<TextAnalyzer>> {
    type Key = (
        std::path::PathBuf,
        Vec<Option<(std::time::SystemTime, u64)>>,
    );
    static CACHE: std::sync::OnceLock<std::sync::Mutex<HashMap<Key, Arc<TextAnalyzer>>>> =
        std::sync::OnceLock::new();

    let no_analyzer_err = || {
        pyo3::exceptions::PyValueError::new_err(
            "index has no analyzer/vocab (build with BOWIndexBuilder to enable matchop query \
             strings); pass the structured query form with term ids instead",
        )
    };
    let source = source_path_for_resolver(index).ok_or_else(no_analyzer_err)?;
    let path_str = source.to_str().ok_or_else(no_analyzer_err)?;

    let stamps = ["analyzer.cbor", "vocab.fst"]
        .iter()
        .map(|f| {
            std::fs::metadata(source.join(f))
                .ok()
                .and_then(|m| Some((m.modified().ok()?, m.len())))
        })
        .collect();
    let key = (source.to_path_buf(), stamps);

    let cache = CACHE.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
    if let Some(analyzer) = cache.lock().unwrap().get(&key) {
        return Ok(analyzer.clone());
    }
    let analyzer = Arc::new(
        PyTextAnalyzer::from_index(path_str)
            .map(|a| a.inner)
            .map_err(|_| no_analyzer_err())?,
    );
    cache.lock().unwrap().insert(key, analyzer.clone());
    Ok(analyzer)
}

/// Converts a `{"term": ix}` / `{"term": [ix, weight]}` dict value into a
/// [`QueryNode::Term`].
fn build_term_node(value: &Bound<'_, PyAny>) -> PyResult<QueryNode> {
    if let Ok(ix) = value.extract::<TermIndex>() {
        return Ok(QueryNode::Term {
            term: ix,
            weight: 1.0,
        });
    }
    if let Ok(items) = value.extract::<Vec<Bound<'_, PyAny>>>() {
        if items.len() == 2 {
            if let (Ok(ix), Ok(weight)) =
                (items[0].extract::<TermIndex>(), items[1].extract::<f32>())
            {
                return Ok(QueryNode::Term { term: ix, weight });
            }
        }
    }
    Err(pyo3::exceptions::PyValueError::new_err(
        "'term' value must be an int term id or a [term_id, weight] pair",
    ))
}

/// Converts a `{"combine": [[w1, node1], [w2, node2], ...]}` dict value
/// into a [`QueryNode::Combine`].
fn build_combine_node(value: &Bound<'_, PyAny>) -> PyResult<QueryNode> {
    let items: Vec<Bound<'_, PyAny>> = value.extract().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err(
            "'combine' value must be a list of [weight, node] pairs",
        )
    })?;
    let mut children = Vec::with_capacity(items.len());
    for item in items {
        let pair: Vec<Bound<'_, PyAny>> = item.extract().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err(
                "'combine' entries must be [weight, node] pairs",
            )
        })?;
        if pair.len() != 2 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "'combine' entries must be [weight, node] pairs",
            ));
        }
        let weight: f32 = pair[0].extract().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err("'combine' pair weight must be a number")
        })?;
        let node = build_query_node(&pair[1])?;
        children.push((weight, node));
    }
    Ok(QueryNode::Combine { children })
}

/// Converts a `{"band": [node, node, ...]}` dict value into a
/// [`QueryNode::Band`].
fn build_band_node(value: &Bound<'_, PyAny>) -> PyResult<QueryNode> {
    let items: Vec<Bound<'_, PyAny>> = value.extract().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err("'band' value must be a list of query nodes")
    })?;
    let mut children = Vec::with_capacity(items.len());
    for item in &items {
        children.push(build_query_node(item)?);
    }
    Ok(QueryNode::Band { children })
}

/// Extracts a plain `[ix, ix, ...]` list of term ids, for `syn`/`phrase`/
/// `window.terms`.
fn extract_term_list(value: &Bound<'_, PyAny>, op: &str) -> PyResult<Vec<TermIndex>> {
    value.extract::<Vec<TermIndex>>().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "'{}' value must be a list of term ids (ints)",
            op
        ))
    })
}

/// Converts a `{"window": {"terms": [ix, ...], "width": N}}` dict value
/// into a [`QueryNode::Window`].
fn build_window_node(value: &Bound<'_, PyAny>) -> PyResult<QueryNode> {
    let dict = value.downcast::<PyDict>().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err(
            "'window' value must be a dict with 'terms' and 'width' keys",
        )
    })?;
    let terms_obj = dict.get_item("terms")?.ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("'window' dict is missing the 'terms' key")
    })?;
    let terms = extract_term_list(&terms_obj, "window.terms")?;
    let width_obj = dict.get_item("width")?.ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("'window' dict is missing the 'width' key")
    })?;
    let width: u32 = width_obj
        .extract()
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("'window.width' must be an int"))?;
    Ok(QueryNode::Window { terms, width })
}

/// Converts a structured (pyclass-free) Python query node -- an int term
/// id, or a single-key dict (`term`/`combine`/`syn`/`band`/`phrase`/
/// `window`) -- into a [`QueryNode`]. Does not handle the matchop string
/// form (see [`query_node_from_py`], the entry point that also accepts
/// `str`).
fn build_query_node(obj: &Bound<'_, PyAny>) -> PyResult<QueryNode> {
    if let Ok(ix) = obj.extract::<TermIndex>() {
        return Ok(QueryNode::Term {
            term: ix,
            weight: 1.0,
        });
    }
    let dict = obj.downcast::<PyDict>().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err(
            "query node must be an int (term id) or a single-key dict \
             ('term'/'combine'/'syn'/'band'/'phrase'/'window')",
        )
    })?;
    if dict.len() != 1 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "query dict must have exactly one key, got {}",
            dict.len()
        )));
    }
    let (key_obj, value) = dict.iter().next().expect("dict.len() == 1 checked above");
    let key: String = key_obj
        .extract()
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("query dict key must be a string"))?;

    match key.as_str() {
        "term" => build_term_node(&value),
        "combine" => build_combine_node(&value),
        "syn" => Ok(QueryNode::Syn {
            terms: extract_term_list(&value, "syn")?,
        }),
        "band" => build_band_node(&value),
        "phrase" => Ok(QueryNode::Phrase {
            terms: extract_term_list(&value, "phrase")?,
        }),
        "window" => build_window_node(&value),
        other => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "unknown query operator '{}', expected one of: term, combine, syn, band, phrase, window",
            other
        ))),
    }
}

/// Converts a Python `query` argument (`str | dict | int`) into a
/// [`QueryNode`], resolving matchop text against `index`'s `TextAnalyzer`
/// when `query` is a string.
fn query_node_from_py(obj: &Bound<'_, PyAny>, index: &dyn SparseIndex) -> PyResult<QueryNode> {
    query_node_from_py_cached(obj, index, &mut None)
}

/// [`query_node_from_py`], reusing (or filling) `analyzer` so a batch of
/// matchop strings loads the index's `TextAnalyzer` once.
fn query_node_from_py_cached(
    obj: &Bound<'_, PyAny>,
    index: &dyn SparseIndex,
    analyzer: &mut Option<Arc<TextAnalyzer>>,
) -> PyResult<QueryNode> {
    if let Ok(text) = obj.extract::<String>() {
        let analyzer = match analyzer {
            Some(a) => a.clone(),
            None => analyzer.insert(load_matchop_analyzer(index)?).clone(),
        };
        let resolve = |tok: &str| analyzer.resolve_query_token(tok);
        return query::parse_matchop_with(&text, &resolve).map_err(map_query_error);
    }
    build_query_node(obj)
}

/// Re-raises `err` (same exception type, original as `__cause__`) with the
/// position of the offending query in a batch prefixed to its message.
fn with_query_position(py: Python<'_>, position: usize, err: pyo3::PyErr) -> pyo3::PyErr {
    let wrapped = pyo3::PyErr::from_type(
        err.get_type(py),
        format!("query {position}: {}", err.value(py)),
    );
    wrapped.set_cause(py, Some(err));
    wrapped
}

/// Structured-query batch search shared by `Index` and `ScoredIndex`:
/// every query is converted to a [`QueryNode`] while holding the GIL, then
/// all are searched with [`par_search_detached`]. Results keep the query
/// order; a query that fails to convert or to evaluate raises, naming its
/// position in `queries`.
fn search_query_many_py(
    py: Python<'_>,
    index: &dyn SparseIndex,
    queries: Vec<Bound<'_, PyAny>>,
    top_k: usize,
    search_fn: QuerySearchFn,
) -> PyResult<Vec<Vec<PyScoredDocument>>> {
    let mut analyzer = None;
    let nodes = queries
        .iter()
        .enumerate()
        .map(|(i, q)| {
            query_node_from_py_cached(q, index, &mut analyzer)
                .map_err(|e| with_query_position(py, i, e))
        })
        .collect::<PyResult<Vec<_>>>()?;
    par_search_detached(py, &nodes, |node| search_fn(index, node, top_k))
        .into_iter()
        .enumerate()
        .map(|(i, r)| {
            r.map(to_py_scored)
                .map_err(|e| with_query_position(py, i, map_query_error(e)))
        })
        .collect()
}

/// Type alias for structured-query search functions.
type QuerySearchFn = fn(
    index: &dyn SparseIndex,
    query: &QueryNode,
    top_k: usize,
) -> Result<Vec<crate::search::ScoredDocument>, QueryError>;

fn query_maxscore_default(
    index: &dyn SparseIndex,
    query: &QueryNode,
    top_k: usize,
) -> Result<Vec<crate::search::ScoredDocument>, QueryError> {
    query::search_maxscore_query(index, query, top_k, MaxScoreOptions::default())
}

/// A single term impact: a (document ID, impact value) pair.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(name = "TermImpact", module = "impact_index")]
struct PyTermImpact {
    /// The impact value.
    #[pyo3(get)]
    value: ImpactValue,

    /// The document identifier.
    #[pyo3(get)]
    docid: DocId,
}

/// A document with its retrieval score, returned by search methods.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(name = "ScoredDocument", module = "impact_index")]
pub struct PyScoredDocument {
    /// The relevance score.
    #[pyo3(get)]
    score: ImpactValue,

    /// The document identifier.
    #[pyo3(get)]
    docid: DocId,
}

/// Iterator over term impacts in a posting list.
///
/// Yields TermImpact objects with (docid, value) pairs.
/// Also provides metadata: length(), max_value(), max_doc_id().
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(name = "SparseIndexIterator", unsendable, module = "impact_index")]
struct PySparseIndexIterator {
    // Use dead code to ensure we have a valid index when iterating
    #[allow(dead_code)]
    index: Arc<Box<dyn SparseIndex>>,
    iter: TermImpactIterator<'static>,
}

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[pymethods]
impl PySparseIndexIterator {
    fn __next__(&mut self) -> PyResult<Option<PyTermImpact>> {
        if let Some(r) = self.iter.next() {
            return Ok(Some(PyTermImpact {
                value: r.value,
                docid: r.docid,
            }));
        }
        Ok(None)
    }

    fn __iter__(slf: PyRef<Self>) -> PyRef<Self> {
        slf
    }

    /// Returns the total number of postings for this term.
    fn length(&self) -> usize {
        self.iter.length()
    }

    /// Returns the maximum impact value for this term.
    fn max_value(&self) -> ImpactValue {
        self.iter.max_value()
    }

    /// Returns the maximum document ID in this posting list.
    fn max_doc_id(&self) -> DocId {
        self.iter.max_doc_id()
    }
}

/// Base class for index views.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(subclass, name = "IndexView", module = "impact_index")]
pub struct PyIndexView {}

/// Doc-id set from a numpy boolean mask (`mask[docid]`) or a sequence of
/// doc ids.
fn doc_set_from_py(obj: &Bound<'_, PyAny>) -> PyResult<DocBitSet> {
    if let Ok(mask) = obj.downcast::<PyArray1<bool>>() {
        let mask = mask.readonly();
        return Ok(DocBitSet::from_mask(mask.as_slice()?));
    }
    let docids: Vec<DocId> = obj.extract().map_err(|_| {
        pyo3::exceptions::PyTypeError::new_err(
            "expected a numpy boolean mask or a sequence of document ids",
        )
    })?;
    Ok(docids.into_iter().collect())
}

/// Filter from the optional `deleted` / `allowed` arguments.
fn doc_filter_from_py(
    deleted: Option<&Bound<'_, PyAny>>,
    allowed: Option<&Bound<'_, PyAny>>,
) -> PyResult<DocSetFilter> {
    Ok(DocSetFilter {
        deleted: deleted.map(doc_set_from_py).transpose()?,
        allowed: allowed.map(doc_set_from_py).transpose()?,
    })
}

/// Filtered search shared by `Index` and `ScoredIndex` (GIL released).
fn filtered_search_py(
    py: Python<'_>,
    index: &dyn SparseIndex,
    py_query: &Bound<'_, PyDict>,
    top_k: usize,
    deleted: Option<&Bound<'_, PyAny>>,
    allowed: Option<&Bound<'_, PyAny>>,
    wand: bool,
) -> PyResult<Vec<PyScoredDocument>> {
    let query: HashMap<usize, ImpactValue> = py_query.extract()?;
    let filter = doc_filter_from_py(deleted, allowed)?;
    let results = py.detach(|| {
        if wand {
            search_wand_filtered(index, &query, top_k, &filter)
        } else {
            search_maxscore_filtered(index, &query, top_k, MaxScoreOptions::default(), &filter)
        }
    });
    Ok(results
        .into_iter()
        .map(|r| PyScoredDocument {
            docid: r.docid,
            score: r.score,
        })
        .collect())
}

/// Quantisation range from Python: `None` (per index), a `(min, max)`
/// pair (fixed) or a `QuantizerParams` (reference).
fn quantization_range_from_py(obj: Option<&Bound<'_, PyAny>>) -> PyResult<QuantizationRange> {
    let Some(obj) = obj else {
        return Ok(QuantizationRange::PerIndex);
    };
    if let Ok(params) = obj.extract::<PyRef<PyQuantizerParams>>() {
        return Ok(QuantizationRange::Reference(params.0));
    }
    let (min, max): (ImpactValue, ImpactValue) = obj.extract().map_err(|_| {
        pyo3::exceptions::PyTypeError::new_err(
            "quantization must be None, a (min, max) pair or a QuantizerParams",
        )
    })?;
    if !(min < max) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "quantization range: min ({min}) must be below max ({max})"
        )));
    }
    Ok(QuantizationRange::Fixed { min, max })
}

/// Parameters of a quantised impact codec, from ``Index.quantizer()``.
///
/// Level ``q`` decodes to ``q * step + min + step / 2``; values outside
/// ``[min, max]`` are clamped. Passed as ``quantization=`` to
/// ``Index.compress``, they make the new index decode impacts exactly like
/// the one they come from, so the scores of segments are comparable.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(name = "QuantizerParams", module = "impact_index", frozen)]
#[derive(Clone)]
pub struct PyQuantizerParams(QuantizerParams);

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[pymethods]
impl PyQuantizerParams {
    /// Parameters tiling ``[min, max]`` with ``2**nbits`` levels.
    #[new]
    fn new(nbits: u32, min: ImpactValue, max: ImpactValue) -> PyResult<Self> {
        if !(1..=16).contains(&nbits) || !(min < max) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "nbits must be in 1..=16 and min below max",
            ));
        }
        Ok(Self(QuantizerParams::new(nbits, min, max)))
    }

    /// Number of bits per quantised value.
    #[getter]
    fn nbits(&self) -> u32 {
        self.0.nbits
    }

    /// Lower bound of the range.
    #[getter]
    fn min(&self) -> ImpactValue {
        self.0.min
    }

    /// Upper bound of the range.
    #[getter]
    fn max(&self) -> ImpactValue {
        self.0.max
    }

    /// Quantisation step.
    #[getter]
    fn step(&self) -> ImpactValue {
        self.0.step
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.0 == other.0
    }

    fn __repr__(&self) -> String {
        format!(
            "QuantizerParams(nbits={}, min={}, max={}, step={})",
            self.0.nbits, self.0.min, self.0.max, self.0.step
        )
    }
}

/// A loaded sparse index that supports searching and iteration.
///
/// Use ``Index.load(folder, in_memory)`` to load an existing index,
/// or build one with ``IndexBuilder``.
///
/// Example:
///
/// ```python,ignore
/// import impact_index
/// index = impact_index.Index.load("/path/to/index", in_memory=True)
/// results = index.search_wand({42: 1.5, 100: 0.8}, top_k=10)
/// for doc in results:
///     print(doc.docid, doc.score)
/// ```
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(name = "Index", extends=PyIndexView, module = "impact_index")]
pub struct PySparseIndex {
    index: Arc<Box<dyn SparseIndex>>,
    /// Impacts clamped by the `compress` call that produced this index
    /// (`None` for an index built or loaded otherwise).
    clamped_impacts: Option<u64>,
}

/// Search shared by `Index` and `ScoredIndex` (GIL released during the
/// search, so concurrent Python threads run in parallel).
fn search_py(
    py: Python<'_>,
    index: &dyn SparseIndex,
    py_query: &Bound<'_, PyDict>,
    top_k: usize,
    search_fn: SearchFn,
) -> PyResult<Vec<PyScoredDocument>> {
    let query: HashMap<usize, ImpactValue> = py_query.extract()?;
    let results = py.detach(|| search_fn(index, &query, top_k));
    Ok(to_py_scored(results))
}

/// Batch search shared by `Index` and `ScoredIndex`: the queries run on the
/// rayon thread pool with the GIL released; results keep the query order.
fn search_many_py(
    py: Python<'_>,
    index: &dyn SparseIndex,
    queries: Vec<HashMap<usize, ImpactValue>>,
    top_k: usize,
    search_fn: SearchFn,
) -> PyResult<Vec<Vec<PyScoredDocument>>> {
    let results = par_search_detached(py, &queries, |query| search_fn(index, query, top_k));
    Ok(results.into_iter().map(to_py_scored).collect())
}

/// Runs `search` over every query on the rayon thread pool with the GIL
/// released, keeping the query order (shared by the `_many` methods).
fn par_search_detached<Q: Sync, R: Send>(
    py: Python<'_>,
    queries: &[Q],
    search: impl Fn(&Q) -> R + Sync + Send,
) -> Vec<R> {
    py.detach(|| queries.par_iter().map(search).collect())
}

/// Async search shared by `Index` and `ScoredIndex` (runs on tokio's
/// blocking pool so the search does not stall the async workers).
fn aio_search_py<'a>(
    py: Python<'a>,
    index: Arc<Box<dyn SparseIndex>>,
    py_query: &Bound<'_, PyDict>,
    top_k: usize,
    search_fn: SearchFn,
) -> PyResult<Bound<'a, PyAny>> {
    let query: HashMap<usize, ImpactValue> = py_query.extract()?;
    pyo3_async_runtimes::tokio::future_into_py(py, async move {
        let results = task::spawn_blocking(move || search_fn(&**index, &query, top_k))
            .await
            .map_err(|e| {
                pyo3::exceptions::PyRuntimeError::new_err(format!("search task failed: {e}"))
            })?;
        Ok(to_py_scored(results))
    })
}

fn to_py_scored(results: Vec<crate::search::ScoredDocument>) -> Vec<PyScoredDocument> {
    results
        .into_iter()
        .map(|r| PyScoredDocument {
            docid: r.docid,
            score: r.score,
        })
        .collect()
}

fn maxscore_default(
    index: &dyn SparseIndex,
    query: &HashMap<TermIndex, ImpactValue>,
    top_k: usize,
) -> Vec<crate::search::ScoredDocument> {
    search_maxscore(index, query, top_k, MaxScoreOptions::default())
}

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[pymethods]
impl PySparseIndex {
    /// Returns an iterator over the posting list for the given term index.
    fn postings(&self, term: TermIndex) -> PyResult<PySparseIndexIterator> {
        Ok(PySparseIndexIterator {
            index: self.index.clone(),
            // TODO: ugly but works since index is up here
            iter: unsafe { extend_lifetime(self.index.block_iterator(term)) },
        })
    }

    /// Returns the number of distinct terms in the index.
    fn num_postings(&self) -> usize {
        self.index.len()
    }

    /// Search the index (deprecated, use search_wand instead).
    fn search(
        &self,
        py: Python<'_>,
        py_query: &Bound<'_, PyDict>,
        top_k: usize,
    ) -> PyResult<Vec<PyScoredDocument>> {
        search_py(py, &**self.index, py_query, top_k, search_wand)
    }

    /// Search using the WAND algorithm (GIL released).
    fn search_wand(
        &self,
        py: Python<'_>,
        py_query: &Bound<'_, PyDict>,
        top_k: usize,
    ) -> PyResult<Vec<PyScoredDocument>> {
        search_py(py, &**self.index, py_query, top_k, search_wand)
    }

    /// Search using the MaxScore algorithm (GIL released).
    fn search_maxscore(
        &self,
        py: Python<'_>,
        py_query: &Bound<'_, PyDict>,
        top_k: usize,
    ) -> PyResult<Vec<PyScoredDocument>> {
        search_py(py, &**self.index, py_query, top_k, maxscore_default)
    }

    /// Search a batch of queries with WAND, in parallel on a Rust thread
    /// pool with the GIL released. Returns one result list per query, in
    /// the order of ``queries``.
    fn search_wand_many(
        &self,
        py: Python<'_>,
        queries: Vec<HashMap<usize, ImpactValue>>,
        top_k: usize,
    ) -> PyResult<Vec<Vec<PyScoredDocument>>> {
        search_many_py(py, &**self.index, queries, top_k, search_wand)
    }

    /// Search a batch of queries with MaxScore (see ``search_wand_many``).
    fn search_maxscore_many(
        &self,
        py: Python<'_>,
        queries: Vec<HashMap<usize, ImpactValue>>,
        top_k: usize,
    ) -> PyResult<Vec<Vec<PyScoredDocument>>> {
        search_many_py(py, &**self.index, queries, top_k, maxscore_default)
    }

    /// Search using MaxScore, skipping filtered documents.
    ///
    /// Args:
    ///     deleted: Documents never returned (e.g. tombstones), as a numpy
    ///         boolean mask indexed by docid or a sequence of docids.
    ///     allowed: If given, only these documents may be returned (same
    ///         forms as ``deleted``).
    ///
    /// The filter is applied before heap insertion, so the result is
    /// exactly the top-k of the accepted documents. Docids are the original
    /// ones for a reordered index.
    #[pyo3(signature = (py_query, top_k, deleted=None, allowed=None))]
    fn search_maxscore_filtered(
        &self,
        py: Python<'_>,
        py_query: &Bound<'_, PyDict>,
        top_k: usize,
        deleted: Option<&Bound<'_, PyAny>>,
        allowed: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<PyScoredDocument>> {
        filtered_search_py(py, &**self.index, py_query, top_k, deleted, allowed, false)
    }

    /// Search using WAND, skipping filtered documents (see
    /// ``search_maxscore_filtered``).
    #[pyo3(signature = (py_query, top_k, deleted=None, allowed=None))]
    fn search_wand_filtered(
        &self,
        py: Python<'_>,
        py_query: &Bound<'_, PyDict>,
        top_k: usize,
        deleted: Option<&Bound<'_, PyAny>>,
        allowed: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<PyScoredDocument>> {
        filtered_search_py(py, &**self.index, py_query, top_k, deleted, allowed, true)
    }

    /// Quantisation parameters of a compressed index with quantised
    /// impacts (``None`` otherwise). Pass them as ``quantization=`` to
    /// ``compress`` so that another index (segment) decodes impacts
    /// exactly like this one.
    fn quantizer(&self) -> Option<PyQuantizerParams> {
        self.index.quantizer().map(PyQuantizerParams)
    }

    /// Number of impacts outside the quantisation range, clamped by the
    /// ``compress`` call that returned this index (``None`` if the index
    /// was loaded or built otherwise). Always 0 for a per-index range.
    #[getter]
    fn clamped_impacts(&self) -> Option<u64> {
        self.clamped_impacts
    }

    /// Async version of search_wand.
    fn aio_search_wand<'a>(
        &self,
        py: Python<'a>,
        py_query: &Bound<'_, PyDict>,
        top_k: usize,
    ) -> PyResult<Bound<'a, PyAny>> {
        aio_search_py(py, self.index.clone(), py_query, top_k, search_wand)
    }

    /// Async version of search_maxscore.
    fn aio_search_maxscore<'a>(
        &self,
        py: Python<'a>,
        py_query: &Bound<'_, PyDict>,
        top_k: usize,
    ) -> PyResult<Bound<'a, PyAny>> {
        aio_search_py(py, self.index.clone(), py_query, top_k, maxscore_default)
    }

    /// Convert the index into BMP format.
    fn to_bmp(&self, output: &str, bsize: usize, compress_range: bool) -> PyResult<()> {
        let index = self.index.clone();
        let output_path = PathBuf::from_str(output).expect("cannot use path");
        index
            .convert_to_bmp(&output_path, bsize, compress_range)
            .expect("Failed to write the BMP file");
        Ok(())
    }

    /// Convert into a BMP index using streaming (memory-efficient) method.
    fn to_bmp_streaming(&self, output: &str, bsize: usize, compress_range: bool) -> PyResult<()> {
        let index = self.index.clone();
        let output_path = PathBuf::from_str(output).expect("cannot use path");
        index
            .convert_to_bmp_streaming(&output_path, bsize, compress_range)
            .expect("Failed to write the BMP file");
        Ok(())
    }

    /// Convert into a Seismic index directory (approximate search, opened
    /// with `SeismicSearcher`). Defaults follow Seismic's recommendations
    /// for SPLADE on MS MARCO. Requires the `seismic` cargo feature.
    #[cfg(feature = "seismic")]
    #[pyo3(signature = (output, n_postings=6000, centroid_fraction=0.1, summary_energy=0.4, max_fraction=1.5, knn=0))]
    fn to_seismic(
        &self,
        py: Python<'_>,
        output: &str,
        n_postings: usize,
        centroid_fraction: f32,
        summary_energy: f32,
        max_fraction: f32,
        knn: usize,
    ) -> PyResult<()> {
        let index = self.index.clone();
        let output_path = PathBuf::from(output);
        let config = crate::seismic::SeismicConfig {
            n_postings,
            centroid_fraction,
            summary_energy,
            max_fraction,
            knn,
            ..Default::default()
        };
        py.detach(|| index.convert_to_seismic(&output_path, &config))
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))
    }

    /// Get the text analyzer for this index (stemmer, stop words, vocabulary).
    ///
    /// Get the text analyzer for this index (if available).
    fn analyzer(&self) -> PyResult<PyTextAnalyzer> {
        let source = self.index.source_path().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err(
                "Index has no source path — cannot load analyzer.",
            )
        })?;
        PyTextAnalyzer::from_index(source.to_str().unwrap())
    }

    /// Create a scored index that applies a scoring model to raw postings.
    ///
    /// Document metadata (lengths) is loaded automatically from the index.
    fn with_scoring(&self, py: Python<'_>, scoring: &PyBM25Scoring) -> PyResult<Py<PyAny>> {
        let doc_meta = crate::index::SparseIndex::doc_meta(&**self.index).ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err(
                "Index has no document metadata. Build with BOWIndexBuilder for BM25.",
            )
        })?;
        // Clone into Arc for ScoredIndex
        let doc_meta = Arc::new(crate::docmeta::DocMetadata::from_lengths(
            doc_meta.doc_lengths.clone(),
        ));

        let model = Box::new(
            BM25Scoring::with_variant(scoring.k1, scoring.b, scoring.variant).with_k3(scoring.k3),
        );
        let scored = ScoredIndex::new(self.index.clone(), doc_meta, model);
        let scored_box: Arc<Box<dyn SparseIndex>> = Arc::new(Box::new(scored));

        let base = PyClassInitializer::from(PyIndexView {});
        let sub = base.add_subclass(PyScoredIndex { index: scored_box });
        Ok(Py::new(py, sub)?.into_any())
    }

    /// Compress the index with SIMD bitpacking and quantization.
    ///
    /// Creates a compressed index at the given path with block-max metadata
    /// for efficient pruning during search. Returns the compressed index.
    ///
    /// Args:
    ///     output_folder: Directory to write the compressed index to.
    ///     block_size: Number of postings per block (default: 128).
    ///     nbits: Quantization bits for impact values. Default 0 means
    ///         lossless integer bitpacking (best for BM25 with integer TF).
    ///         Set to 8 or 16 for quantized float compression.
    ///     in_memory: Load the compressed index in memory (default: True).
    ///     quantization: Range of the quantised impacts: ``None`` (default)
    ///         for this index's min/max, a ``(min, max)`` pair for a fixed
    ///         range, or the ``QuantizerParams`` of another index
    ///         (``other.quantizer()``) to decode impacts exactly like it.
    ///         The last two make scores comparable across indices
    ///         (segments); values outside the range are clamped, and
    ///         counted in ``clamped_impacts`` of the returned index. A
    ///         ``QuantizerParams`` also sets the number of bits, so
    ///         ``nbits`` may then be left to 0.
    #[pyo3(signature = (output_folder, block_size=128, nbits=0, in_memory=true, quantization=None))]
    fn compress(
        &self,
        py: Python<'_>,
        output_folder: &str,
        block_size: usize,
        nbits: u32,
        in_memory: bool,
        quantization: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let range = quantization_range_from_py(quantization)?;
        let impacts_factory: Box<dyn compress::ImpactCompressorFactory> = match range {
            // Lossless integer bitpacking (best for BM25 integer TF counts)
            QuantizationRange::PerIndex if nbits == 0 => {
                Box::new(compress::impact::BitPackedIntCompressor {})
            }
            // Quantized float compression
            QuantizationRange::PerIndex => {
                Box::new(compress::impact::QuantizedBitPackedFactory { nbits })
            }
            QuantizationRange::Fixed { .. } if nbits == 0 => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "a (min, max) quantization range needs nbits > 0",
                ))
            }
            range => Box::new(compress::impact::RangedQuantizerFactory {
                nbits,
                range,
                codec: compress::impact::QuantizerCodec::BitPacked,
            }),
        };
        let transform = CompressionTransform {
            max_block_size: block_size,
            doc_ids_compressor_factory: Box::new(PForCompressor {}),
            impacts_compressor_factory: impacts_factory,
            positions_codec: None,
        };
        let path = Path::new(output_folder);
        let report = transform
            .compress(path, &**self.index)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{}", e)))?;

        // Let the source index save its auxiliary data to the compressed dir
        self.index
            .save_auxiliary(path)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{}", e)))?;

        let base = PyClassInitializer::from(PyIndexView {});
        let sub = base.add_subclass(PySparseIndex {
            index: Arc::new(load_index(path, in_memory)),
            clamped_impacts: Some(report.clamped_impacts),
        });
        Ok(Py::new(py, sub)?.into_any())
    }

    /// Reorder documents by recursive graph bisection (BP), then compress.
    ///
    /// Renumbers document ids so that documents sharing many terms end up
    /// with nearby ids: posting-list gaps shrink (smaller/faster
    /// compressed index) and per-block impact maxima / minimum document
    /// lengths become skewed instead of near-uniform, which sharpens
    /// block-max and P1a `min_dl` pruning (see `optimizations.md`, P2).
    ///
    /// Reordering is transparent to search: results returned by
    /// ``search_maxscore``/``search_wand`` on a reordered index carry the
    /// ORIGINAL document ids (translated automatically), so no caller-side
    /// mapping is needed. ``reorder_map()`` exposes the raw internal
    /// mapping for advanced uses.
    ///
    /// Args:
    ///     output_folder: Directory to write the reordered, compressed
    ///         index to.
    ///     block_size: Number of postings per block (default: 128).
    ///     nbits: Quantization bits for impact values (see ``compress``).
    ///     in_memory: Load the resulting index in memory (default: True).
    ///     leaf_size: Stop recursing once a subtree has at most this many
    ///         documents (default: 64).
    ///     max_iters: Maximum swap iterations per recursion level
    ///         (default: 20).
    #[pyo3(signature = (output_folder, block_size=128, nbits=0, in_memory=true, leaf_size=64, max_iters=20))]
    fn reorder(
        &self,
        py: Python<'_>,
        output_folder: &str,
        block_size: usize,
        nbits: u32,
        in_memory: bool,
        leaf_size: usize,
        max_iters: usize,
    ) -> PyResult<Py<PyAny>> {
        let impacts_factory: Box<dyn compress::ImpactCompressorFactory> = if nbits == 0 {
            Box::new(compress::impact::BitPackedIntCompressor {})
        } else {
            Box::new(compress::impact::QuantizedBitPackedFactory { nbits })
        };
        let sink = Box::new(CompressionTransform {
            max_block_size: block_size,
            doc_ids_compressor_factory: Box::new(PForCompressor {}),
            impacts_compressor_factory: impacts_factory,
            positions_codec: None,
        });
        let transform = crate::transforms::reorder::ReorderTransform {
            sink,
            options: crate::transforms::reorder::BpOptions {
                leaf_size,
                max_iters,
                ..Default::default()
            },
        };
        let path = Path::new(output_folder);
        transform
            .process(path, &**self.index)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{}", e)))?;

        // `ReorderTransform` already wrote the (permuted) docmeta itself;
        // copy vocab/analyzer only -- `save_auxiliary` would overwrite
        // docmeta with the *original*, un-reordered lengths.
        self.index
            .save_vocab_and_analyzer(path)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{}", e)))?;

        let base = PyClassInitializer::from(PyIndexView {});
        let sub = base.add_subclass(PySparseIndex {
            index: Arc::new(load_index(path, in_memory)),
            clamped_impacts: None,
        });
        Ok(Py::new(py, sub)?.into_any())
    }

    /// Document-id reorder map (`new_docid -> original_docid`), if this
    /// index was produced by ``reorder()`` (or a ``ReorderTransform``).
    ///
    /// Search results are already translated to original document ids
    /// automatically, so most callers never need this. It exposes the raw
    /// internal permutation (``reorder_map()[internal_docid] ==
    /// original_docid``) for advanced uses such as interpreting raw
    /// posting iterators. Returns ``None`` for an index that was never
    /// reordered.
    fn reorder_map(&self) -> Option<Vec<DocId>> {
        self.index.reorder_map().cloned()
    }

    /// Load an index from a directory.
    #[staticmethod]
    fn load(py: Python<'_>, folder: &str, in_memory: bool) -> PyResult<Py<PyAny>> {
        let base = PyClassInitializer::from(PyIndexView {});
        let sub = base.add_subclass(PySparseIndex {
            index: Arc::new(load_index(Path::new(folder), in_memory)),
            clamped_impacts: None,
        });
        Ok(Py::new(py, sub)?.into_any())
    }

    /// Migrate an index directory to the format version this library expects.
    ///
    /// Raised by ``Index.load`` (and internal loaders) when an index
    /// directory's ``manifest.json`` records an older ``format_version``
    /// than this library supports: call ``Index.update(path)`` first, then
    /// retry loading.
    ///
    /// Args:
    ///     path: Directory containing the index to migrate.
    ///     dest: If given, write the migrated index there instead of
    ///         migrating in place (``path`` is left untouched).
    ///
    /// Returns:
    ///     The directory holding the migrated index (``dest`` if given,
    ///     otherwise ``path``).
    #[staticmethod]
    #[pyo3(signature = (path, dest=None))]
    fn update(path: &str, dest: Option<&str>) -> PyResult<String> {
        let dest_path = dest.map(PathBuf::from);
        let result_path = crate::manifest::update_index(Path::new(path), dest_path.as_deref())
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        Ok(result_path.to_string_lossy().into_owned())
    }

    /// Search using WAND over a structured (matchop-style) query.
    ///
    /// ``query`` is a matchop string (e.g.
    /// ``"#combine(quick #1(brown fox) #band(lazy dog))"``), a bare term id
    /// (int), or a nested dict: ``{"term": ix}``/``{"term": [ix, weight]}``,
    /// ``{"combine": [[w1, node1], [w2, node2], ...]}``, ``{"syn": [ix,
    /// ...]}``, ``{"band": [node, ...]}``, ``{"phrase": [ix, ...]}``, or
    /// ``{"window": {"terms": [ix, ...], "width": N}}``. Matchop strings
    /// need an analyzer/vocab (built via ``BOWIndexBuilder``); phrase/
    /// window operators need an index built with ``positions=True``.
    fn search_wand_query(
        &self,
        py: Python<'_>,
        query: &Bound<'_, PyAny>,
        top_k: usize,
    ) -> PyResult<Py<PyAny>> {
        let node = query_node_from_py(query, &**self.index)?;
        let results =
            query::search_wand_query(&**self.index, &node, top_k).map_err(map_query_error)?;
        let v: Vec<PyScoredDocument> = results
            .into_iter()
            .map(|r| PyScoredDocument {
                docid: r.docid,
                score: r.score,
            })
            .collect();
        Ok(pyo3::IntoPyObject::into_pyobject(v, py)?.into())
    }

    /// Search using MaxScore over a structured (matchop-style) query. Same
    /// ``query`` forms as [`search_wand_query`](Self::search_wand_query).
    fn search_maxscore_query(
        &self,
        py: Python<'_>,
        query: &Bound<'_, PyAny>,
        top_k: usize,
    ) -> PyResult<Py<PyAny>> {
        let node = query_node_from_py(query, &**self.index)?;
        let options = MaxScoreOptions::default();
        let results = query::search_maxscore_query(&**self.index, &node, top_k, options)
            .map_err(map_query_error)?;
        let v: Vec<PyScoredDocument> = results
            .into_iter()
            .map(|r| PyScoredDocument {
                docid: r.docid,
                score: r.score,
            })
            .collect();
        Ok(pyo3::IntoPyObject::into_pyobject(v, py)?.into())
    }

    /// Search a batch of structured queries with WAND, in parallel on a
    /// Rust thread pool with the GIL released. Each query may take any form
    /// accepted by ``search_wand_query`` (forms can be mixed); queries are
    /// parsed before the GIL is released. Returns one result list per query,
    /// in the order of ``queries``. A query that fails to parse or evaluate
    /// raises (the message starts with ``query <position>:``); one that
    /// matches nothing (e.g. only unknown words or stop words) yields an
    /// empty list, as with ``search_wand_query``.
    fn search_wand_query_many(
        &self,
        py: Python<'_>,
        queries: Vec<Bound<'_, PyAny>>,
        top_k: usize,
    ) -> PyResult<Vec<Vec<PyScoredDocument>>> {
        search_query_many_py(py, &**self.index, queries, top_k, query::search_wand_query)
    }

    /// Search a batch of structured queries with MaxScore (see
    /// ``search_wand_query_many``).
    fn search_maxscore_query_many(
        &self,
        py: Python<'_>,
        queries: Vec<Bound<'_, PyAny>>,
        top_k: usize,
    ) -> PyResult<Vec<Vec<PyScoredDocument>>> {
        search_query_many_py(py, &**self.index, queries, top_k, query_maxscore_default)
    }
}

/// Configuration options for IndexBuilder.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(name = "BuilderOptions", module = "impact_index")]
struct PyBuilderOptions(BuilderOptions);

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[pymethods]
impl PyBuilderOptions {
    #[new]
    fn new() -> Self {
        PyBuilderOptions {
            0: BuilderOptions::default(),
        }
    }
    #[getter]
    fn checkpoint_frequency(&self) -> DocId {
        self.0.checkpoint_frequency
    }

    #[setter]
    fn set_checkpoint_frequency(&mut self, value: DocId) {
        self.0.checkpoint_frequency = value;
    }

    #[getter]
    fn in_memory_threshold(&self) -> usize {
        self.0.in_memory_threshold
    }

    #[setter]
    fn set_in_memory_threshold(&mut self, value: usize) {
        self.0.in_memory_threshold = value;
    }

    /// Store token positions alongside postings, for phrase/window
    /// structured queries later. See ``BOWIndexBuilder(..., positions=True)``.
    #[getter]
    fn positions(&self) -> bool {
        self.0.positions
    }

    #[setter]
    fn set_positions(&mut self, value: bool) {
        self.0.positions = value;
    }
}

/// Builds a sparse index from document impact vectors.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(name = "IndexBuilder", module = "impact_index")]
pub struct PyIndexBuilder {
    inner: Arc<Mutex<IndexerEnum>>,
}

/// Type-erased wrapper around generic `Indexer<V>`.
enum IndexerEnum {
    F32(SparseIndexer<f32>),
    F64(SparseIndexer<f64>),
    F16(SparseIndexer<half::f16>),
    BF16(SparseIndexer<half::bf16>),
    I32(SparseIndexer<i32>),
    I64(SparseIndexer<i64>),
}

/// Helper to add a document with f32 values to a typed indexer.
fn add_to_indexer<V: PostingValue>(
    indexer: &mut SparseIndexer<V>,
    docid: DocId,
    terms: &Bound<'_, PyArray1<TermIndex>>,
    values: &Bound<'_, PyArray1<f32>>,
) -> PyResult<()> {
    let terms_array = unsafe { terms.as_array() };
    let values_f32 = unsafe { values.as_array() };

    let converted: Vec<V> = values_f32
        .iter()
        .map(|&v| convert_f64_to_posting_value::<V>(v as f64))
        .collect();
    let values_array = ndarray::Array::from_vec(converted);
    indexer.add(docid, &terms_array, &values_array)?;
    Ok(())
}

/// Convert an f64 to a PostingValue type.
fn convert_f64_to_posting_value<V: PostingValue>(v: f64) -> V {
    use std::any::TypeId;
    let id = TypeId::of::<V>();
    unsafe {
        if id == TypeId::of::<f32>() {
            let val = v as f32;
            *(&val as *const f32 as *const V)
        } else if id == TypeId::of::<f64>() {
            *(&v as *const f64 as *const V)
        } else if id == TypeId::of::<half::f16>() {
            let val = half::f16::from_f64(v);
            *(&val as *const half::f16 as *const V)
        } else if id == TypeId::of::<half::bf16>() {
            let val = half::bf16::from_f64(v);
            *(&val as *const half::bf16 as *const V)
        } else if id == TypeId::of::<i32>() {
            let val = v as i32;
            *(&val as *const i32 as *const V)
        } else if id == TypeId::of::<i64>() {
            let val = v as i64;
            *(&val as *const i64 as *const V)
        } else {
            panic!("Unknown PostingValue type")
        }
    }
}

unsafe fn extend_lifetime<'b>(r: TermImpactIterator<'b>) -> TermImpactIterator<'static> {
    std::mem::transmute::<TermImpactIterator<'b>, TermImpactIterator<'static>>(r)
}

// gen_stub_pymethods skipped: PyArray1<usize> not supported
// https://github.com/Jij-Inc/pyo3-stub-gen/issues/97
// gen_stub_pymethods skipped: (Self, Parent) return in #[new] unsupported
#[pymethods]
impl PyIndexBuilder {
    /// Create a new IndexBuilder.
    #[new]
    #[pyo3(signature = (folder, options=None, dtype=None))]
    fn new(
        folder: &str,
        options: Option<&PyBuilderOptions>,
        dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let builder_options = match &options {
            Some(_options) => _options.0.clone(),
            None => BuilderOptions::default(),
        };

        let dtype_str: String = match dtype {
            None => "float32".to_string(),
            Some(obj) => {
                if let Ok(s) = obj.extract::<String>() {
                    s
                } else {
                    match obj.getattr("name") {
                        Ok(name) => name.extract::<String>()?,
                        Err(_) => obj.str()?.extract::<String>()?,
                    }
                }
            }
        };

        let path = Path::new(folder);
        let inner = match dtype_str.as_str() {
            "float32" | "f32" => IndexerEnum::F32(SparseIndexer::new(path, &builder_options)),
            "float64" | "f64" => IndexerEnum::F64(SparseIndexer::new(path, &builder_options)),
            "float16" | "f16" => IndexerEnum::F16(SparseIndexer::new(path, &builder_options)),
            "bfloat16" | "bf16" => IndexerEnum::BF16(SparseIndexer::new(path, &builder_options)),
            "int32" | "i32" => IndexerEnum::I32(SparseIndexer::new(path, &builder_options)),
            "int64" | "i64" => IndexerEnum::I64(SparseIndexer::new(path, &builder_options)),
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Unknown dtype '{}', expected one of: float32, float64, float16, bfloat16, int32, int64",
                    other
                )));
            }
        };

        Ok(PyIndexBuilder {
            inner: Arc::new(Mutex::new(inner)),
        })
    }

    /// Add a document to the index.
    fn add(
        &mut self,
        docid: DocId,
        terms: &Bound<'_, PyArray1<TermIndex>>,
        values: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let py = values.py();
        let np = py.import("numpy")?;
        let values_f32: Bound<'_, PyArray1<f32>> = np
            .call_method1("asarray", (values,))?
            .call_method1("astype", ("float32",))?
            .extract()?;

        let mut inner = self.inner.blocking_lock();
        match &mut *inner {
            IndexerEnum::F32(indexer) => add_to_indexer(indexer, docid, terms, &values_f32),
            IndexerEnum::F64(indexer) => add_to_indexer(indexer, docid, terms, &values_f32),
            IndexerEnum::F16(indexer) => add_to_indexer(indexer, docid, terms, &values_f32),
            IndexerEnum::BF16(indexer) => add_to_indexer(indexer, docid, terms, &values_f32),
            IndexerEnum::I32(indexer) => add_to_indexer(indexer, docid, terms, &values_f32),
            IndexerEnum::I64(indexer) => add_to_indexer(indexer, docid, terms, &values_f32),
        }
    }

    /// Returns the document ID from the last checkpoint, or None.
    fn get_checkpoint_doc_id(&self) -> Option<DocId> {
        let inner = self.inner.blocking_lock();
        match &*inner {
            IndexerEnum::F32(indexer) => indexer.get_checkpoint_doc_id(),
            IndexerEnum::F64(indexer) => indexer.get_checkpoint_doc_id(),
            IndexerEnum::F16(indexer) => indexer.get_checkpoint_doc_id(),
            IndexerEnum::BF16(indexer) => indexer.get_checkpoint_doc_id(),
            IndexerEnum::I32(indexer) => indexer.get_checkpoint_doc_id(),
            IndexerEnum::I64(indexer) => indexer.get_checkpoint_doc_id(),
        }
    }

    /// Finalize the index and return a searchable Index.
    fn build(&mut self, py: Python<'_>, in_memory: bool) -> PyResult<Py<PyAny>> {
        let mut inner = self.inner.blocking_lock();

        macro_rules! build_index {
            ($indexer:expr) => {{
                let folder = $indexer.folder().to_path_buf();
                $indexer.build().expect("Error while building index");
                let base = PyClassInitializer::from(PyIndexView {});
                let index = $indexer.to_index(in_memory);
                let sub = base.add_subclass(PySparseIndex {
                    index: Arc::new(Box::new(index)),
                    clamped_impacts: None,
                });
                Ok(Py::new(py, sub)?.into_any())
            }};
        }

        match &mut *inner {
            IndexerEnum::F32(indexer) => build_index!(indexer),
            IndexerEnum::F64(indexer) => build_index!(indexer),
            IndexerEnum::F16(indexer) => build_index!(indexer),
            IndexerEnum::BF16(indexer) => build_index!(indexer),
            IndexerEnum::I32(indexer) => build_index!(indexer),
            IndexerEnum::I64(indexer) => build_index!(indexer),
        }
    }
}

/// Base class for document ID compressors.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(name = "DocIdCompressor", subclass, module = "impact_index")]
pub struct PyDocIdCompressor {
    inner: Arc<Box<dyn compress::DocIdCompressorFactory>>,
}

/// Elias-Fano encoding for document ID compression.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(name="EliasFanoCompressor", extends=PyDocIdCompressor, module = "impact_index")]
pub struct PyEliasFanoCompressor {}

// gen_stub_pymethods skipped: (Self, Parent) return in #[new] unsupported
#[pymethods]
impl PyEliasFanoCompressor {
    #[new]
    fn new() -> (Self, PyDocIdCompressor) {
        (
            Self {},
            PyDocIdCompressor {
                inner: Arc::new(Box::new(EliasFanoCompressor {})),
            },
        )
    }
}

/// SIMD bitpacking for document ID compression (faster than Elias-Fano).
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(name="BitPackingCompressor", extends=PyDocIdCompressor, module = "impact_index")]
pub struct PyBitPackingCompressor {}

// gen_stub_pymethods skipped: (Self, Parent) return in #[new] unsupported
#[pymethods]
impl PyBitPackingCompressor {
    #[new]
    fn new() -> (Self, PyDocIdCompressor) {
        (
            Self {},
            PyDocIdCompressor {
                inner: Arc::new(Box::new(BitPackingCompressor {})),
            },
        )
    }
}

/// PFOR-delta doc ID compressor (better compression than BitPacking with outliers).
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(name="PForCompressor", extends=PyDocIdCompressor, module = "impact_index")]
pub struct PyPForCompressor {}

// gen_stub_pymethods skipped: (Self, Parent) return in #[new] unsupported
#[pymethods]
impl PyPForCompressor {
    #[new]
    fn new() -> (Self, PyDocIdCompressor) {
        (
            Self {},
            PyDocIdCompressor {
                inner: Arc::new(Box::new(PForCompressor {})),
            },
        )
    }
}

/// Base class for impact value compressors.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(name = "ImpactCompressor", subclass, module = "impact_index")]
pub struct PyImpactCompressorFactory {
    inner: Arc<Box<dyn compress::ImpactCompressorFactory>>,
}

/// Fixed-range quantizer for impact values.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(name="ImpactQuantizer", extends=PyImpactCompressorFactory, module = "impact_index")]
pub struct PyImpactQuantizer {}

// gen_stub_pymethods skipped: (Self, Parent) return in #[new] unsupported
#[pymethods]
impl PyImpactQuantizer {
    #[new]
    fn new(nbits: u32, min: ImpactValue, max: ImpactValue) -> (Self, PyImpactCompressorFactory) {
        (
            PyImpactQuantizer {},
            PyImpactCompressorFactory {
                inner: Arc::new(Box::new(compress::impact::Quantizer::new(nbits, min, max))),
            },
        )
    }
}

/// Auto-ranging quantizer that determines min/max from the index.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(name="GlobalImpactQuantizer", extends=PyImpactCompressorFactory, module = "impact_index")]
pub struct PyGlobalQuantizerFactory {}

// gen_stub_pymethods skipped: (Self, Parent) return in #[new] unsupported
#[pymethods]
impl PyGlobalQuantizerFactory {
    #[new]
    fn new(nbits: u32) -> (Self, PyImpactCompressorFactory) {
        (
            PyGlobalQuantizerFactory {},
            PyImpactCompressorFactory {
                inner: Arc::new(Box::new(compress::impact::GlobalQuantizerFactory { nbits })),
            },
        )
    }
}

/// SIMD bitpacked integer compressor for raw TF counts.
///
/// For BM25 indices with integer term frequencies, uses ~2-3 bits per value
/// (adaptive per block) vs 8 bits for quantized floats.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(name="BitPackedIntCompressor", extends=PyImpactCompressorFactory, module = "impact_index")]
pub struct PyBitPackedIntCompressor {}

#[pymethods]
impl PyBitPackedIntCompressor {
    #[new]
    fn new() -> (Self, PyImpactCompressorFactory) {
        (
            PyBitPackedIntCompressor {},
            PyImpactCompressorFactory {
                inner: Arc::new(Box::new(compress::impact::BitPackedIntCompressor {})),
            },
        )
    }
}

/// Quantized + adaptive bitpacked compressor for neural IR (SPLADE).
///
/// Quantizes float impacts to N-bit integers, then compresses with
/// adaptive SIMD bitpacking (~3-4 bits/value instead of fixed N bits).
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(name="QuantizedBitPackedCompressor", extends=PyImpactCompressorFactory, module = "impact_index")]
pub struct PyQuantizedBitPackedCompressor {}

#[pymethods]
impl PyQuantizedBitPackedCompressor {
    /// Args:
    ///     nbits: Quantization bits.
    ///     quantization: Range of the quantised impacts, as in
    ///         ``Index.compress``: ``None`` (the index's min/max), a
    ///         ``(min, max)`` pair, or a ``QuantizerParams``.
    #[new]
    #[pyo3(signature = (nbits, quantization=None))]
    fn new(
        nbits: u32,
        quantization: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Self, PyImpactCompressorFactory)> {
        let factory: Box<dyn compress::ImpactCompressorFactory> =
            match quantization_range_from_py(quantization)? {
                QuantizationRange::PerIndex => {
                    Box::new(compress::impact::QuantizedBitPackedFactory { nbits })
                }
                range => Box::new(compress::impact::RangedQuantizerFactory {
                    nbits,
                    range,
                    codec: compress::impact::QuantizerCodec::BitPacked,
                }),
            };
        Ok((
            PyQuantizedBitPackedCompressor {},
            PyImpactCompressorFactory {
                inner: Arc::new(factory),
            },
        ))
    }
}

trait PyTransformFactory: Send + Sync {
    fn create(&self, py: Python<'_>) -> Box<dyn IndexTransform>;
}

/// Base class for index transforms.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(name = "Transform", subclass, module = "impact_index")]
pub struct PyTransform {
    factory: Box<dyn PyTransformFactory>,
}

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[pymethods]
impl PyTransform {
    /// Apply this transform to an index, writing the result to path.
    fn process(&self, py: Python<'_>, path: &str, index: &PySparseIndex) -> PyResult<()> {
        let transform = self.factory.create(py);
        let view = index.index.as_view();
        transform.process(Path::new(path), view)?;
        Ok(())
    }
}

struct PyCompressionTransformFactory {
    max_block_size: usize,
    doc_ids_compressor: Py<PyDocIdCompressor>,
    impacts_compressor: Py<PyImpactCompressorFactory>,
}

impl PyTransformFactory for PyCompressionTransformFactory {
    fn create(&self, py: Python<'_>) -> Box<dyn IndexTransform> {
        let impacts = self.impacts_compressor.bind(py).borrow();
        let docids = self.doc_ids_compressor.bind(py).borrow();
        Box::new(CompressionTransform {
            max_block_size: self.max_block_size,
            impacts_compressor_factory: (*impacts.inner).clone(),
            positions_codec: None,
            doc_ids_compressor_factory: (*docids.inner).clone(),
        })
    }
}

/// Transform that compresses an index using block-based encoding.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(extends=PyTransform, name="CompressionTransform", module = "impact_index")]
pub struct PyCompressionTransform {}

// gen_stub_pymethods skipped: (Self, Parent) return in #[new] unsupported
#[pymethods]
impl PyCompressionTransform {
    #[new]
    fn new(
        max_block_size: usize,
        doc_ids_compressor: Py<PyDocIdCompressor>,
        impacts_compressor: Py<PyImpactCompressorFactory>,
    ) -> (Self, PyTransform) {
        let factory = Box::new(PyCompressionTransformFactory {
            max_block_size,
            doc_ids_compressor,
            impacts_compressor,
        });
        (PyCompressionTransform {}, PyTransform { factory })
    }
}

struct PySplitIndexTransformFactory {
    sink: Py<PyTransform>,
    quantiles: Vec<f64>,
}
impl PyTransformFactory for PySplitIndexTransformFactory {
    fn create(&self, py: Python<'_>) -> Box<dyn IndexTransform> {
        let sink_ref = self.sink.bind(py).borrow();
        let sink = sink_ref.factory.create(py);
        Box::new(SplitIndexTransform {
            sink,
            quantiles: self.quantiles.clone(),
        })
    }
}

/// Transform that splits posting lists by impact quantiles.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(name="SplitIndexTransform", extends=PyTransform, module = "impact_index")]
struct PySplitIndexTransform {}

// gen_stub_pymethods skipped: (Self, Parent) return in #[new] unsupported
#[pymethods]
impl PySplitIndexTransform {
    #[new]
    fn new(quantiles: Vec<f64>, sink: Py<PyTransform>) -> (Self, PyTransform) {
        let factory = Box::new(PySplitIndexTransformFactory { sink, quantiles });
        (PySplitIndexTransform {}, PyTransform { factory })
    }
}

struct PyReorderTransformFactory {
    sink: Py<PyTransform>,
    options: crate::transforms::reorder::BpOptions,
}

impl PyTransformFactory for PyReorderTransformFactory {
    fn create(&self, py: Python<'_>) -> Box<dyn IndexTransform> {
        let sink_ref = self.sink.bind(py).borrow();
        let sink = sink_ref.factory.create(py);
        Box::new(crate::transforms::reorder::ReorderTransform {
            sink,
            options: self.options.clone(),
        })
    }
}

/// Transform that renumbers document ids by recursive graph bisection
/// (BP, see `optimizations.md` P2) before delegating to `sink` (typically
/// a `CompressionTransform`) to write the reordered postings.
///
/// Note: composing this generically (rather than through
/// `Index.reorder(...)`) does not copy vocab/analyzer auxiliary files --
/// callers that need those must copy them separately, the way
/// `Index.compress(...)` does. Permuted `docmeta` and `reorder_map.dat`
/// are always written directly by the transform itself.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(name="ReorderTransform", extends=PyTransform, module = "impact_index")]
struct PyReorderTransform {}

// gen_stub_pymethods skipped: (Self, Parent) return in #[new] unsupported
#[pymethods]
impl PyReorderTransform {
    #[new]
    #[pyo3(signature = (sink, leaf_size=64, max_iters=20, min_df=2, max_df_ratio=0.5))]
    fn new(
        sink: Py<PyTransform>,
        leaf_size: usize,
        max_iters: usize,
        min_df: usize,
        max_df_ratio: f64,
    ) -> (Self, PyTransform) {
        let factory = Box::new(PyReorderTransformFactory {
            sink,
            options: crate::transforms::reorder::BpOptions {
                leaf_size,
                max_iters,
                min_df,
                max_df_ratio,
            },
        });
        (PyReorderTransform {}, PyTransform { factory })
    }
}

/// BMP (Block-Max Pruning) Searcher for fast approximate search
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(name = "BmpSearcher", module = "impact_index")]
pub struct PyBmpSearcher {
    index: bmp::index::inverted_index::Index,
    bfwd: bmp::index::forward_index::BlockForwardIndex,
}

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[pymethods]
impl PyBmpSearcher {
    #[new]
    fn new(path: &str) -> PyResult<Self> {
        let path_buf = PathBuf::from_str(path).expect("Invalid path");
        let (index, bfwd) = bmp::index::from_file(path_buf).map_err(|e| {
            pyo3::exceptions::PyIOError::new_err(format!("Failed to load BMP index: {}", e))
        })?;
        Ok(PyBmpSearcher { index, bfwd })
    }

    #[pyo3(signature = (query, k, alpha=1.0, beta=1.0))]
    fn search(
        &self,
        query: HashMap<String, f32>,
        k: usize,
        alpha: f32,
        beta: f32,
    ) -> PyResult<(Vec<String>, Vec<f32>)> {
        let max_tok_weight = query
            .iter()
            .map(|p| *p.1)
            .filter(|&value| !value.is_nan())
            .max_by(|a, b| a.partial_cmp(b).unwrap())
            .unwrap_or(1.0);

        let mut quant_query: HashMap<String, u32> = HashMap::new();
        let scale: f32 = MAX_TERM_WEIGHT as f32 / max_tok_weight;
        for (key, value) in &query {
            quant_query.insert(key.clone(), (value * scale).ceil() as u32);
        }

        let cursors: Vec<PostingListIterator> = quant_query
            .iter()
            .flat_map(|(token, freq)| self.index.get_cursor(token, *freq))
            .collect();
        let wrapped_cursors = vec![cursors; 1];

        let mut results = b_search_verbose(wrapped_cursors, &self.bfwd, k, alpha, beta, false);

        let doc_lexicon = self.index.documents();
        let mut docnos: Vec<String> = Vec::new();
        let mut scores: Vec<f32> = Vec::new();
        for r in results[0].to_sorted_vec().iter() {
            docnos.push(doc_lexicon[r.doc_id.0 as usize].clone());
            scores.push(r.score.into());
        }
        Ok((docnos, scores))
    }

    fn num_documents(&self) -> usize {
        self.index.num_documents()
    }
}

/// Seismic searcher: approximate top-k retrieval by dot product over the
/// learned impacts (see `SparseIndex.to_seismic`).
#[cfg(feature = "seismic")]
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(name = "SeismicSearcher", module = "impact_index")]
pub struct PySeismicSearcher {
    inner: crate::seismic::SeismicSearcher,
}

#[cfg(feature = "seismic")]
#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[pymethods]
impl PySeismicSearcher {
    #[new]
    fn new(path: &str) -> PyResult<Self> {
        crate::seismic::SeismicSearcher::load(&PathBuf::from(path))
            .map(|inner| Self { inner })
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))
    }

    /// Approximate search: `query` maps term indices to weights.
    ///
    /// Only the `query_cut` highest-weighted terms are traversed, and
    /// blocks scoring below `heap_factor` times the current k-th score are
    /// skipped.
    #[pyo3(signature = (query, top_k, query_cut=10, heap_factor=0.7, n_knn=0))]
    fn search(
        &self,
        py: Python<'_>,
        query: HashMap<usize, ImpactValue>,
        top_k: usize,
        query_cut: usize,
        heap_factor: f32,
        n_knn: usize,
    ) -> Vec<PyScoredDocument> {
        let query: Vec<(usize, ImpactValue)> = query.into_iter().collect();
        let params = crate::seismic::SeismicSearchParams {
            query_cut,
            heap_factor,
            n_knn,
        };
        py.detach(|| self.inner.search(&query, top_k, &params))
            .into_iter()
            .map(|r| PyScoredDocument {
                docid: r.docid,
                score: r.score,
            })
            .collect()
    }

    fn num_documents(&self) -> usize {
        self.inner.num_documents()
    }
}

// --- DocumentStore Python bindings ---

#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(name = "Document", module = "impact_index")]
pub struct PyDocument {
    inner: docstore::Document,
}

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[pymethods]
impl PyDocument {
    #[getter]
    fn internal_id(&self) -> u64 {
        self.inner.internal_id
    }

    #[getter]
    fn keys(&self) -> HashMap<String, String> {
        self.inner.keys.clone()
    }

    #[getter]
    fn content<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.content)
    }
}

#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(name = "DocumentStoreBuilder", module = "impact_index")]
pub struct PyDocumentStoreBuilder {
    builder: Option<docstore::builder::DocumentStoreBuilder>,
}

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[pymethods]
impl PyDocumentStoreBuilder {
    /// Create a new DocumentStoreBuilder.
    ///
    /// Args:
    ///     folder: Directory to write the store into.
    ///     block_size: Uncompressed block size in bytes before flushing.
    ///     zstd_level: zstd compression level.
    ///     checkpoint_frequency: Controls checkpointing/recovery.
    ///
    ///         - ``0`` (default): disabled — output files are truncated on
    ///           open and any existing checkpoint is removed.
    ///         - ``N > 0``: recover from any existing checkpoint, then
    ///           automatically checkpoint every ``N`` added documents.
    ///         - ``None``: recover from any existing checkpoint, but never
    ///           auto-checkpoint — call ``checkpoint()`` manually.
    ///     content: If ``False``, a key-only store: only the keys are
    ///         stored (and can be looked up both ways), not the documents'
    ///         content.
    #[new]
    #[pyo3(signature = (folder, block_size=4096, zstd_level=3, checkpoint_frequency=Some(0), content=true))]
    fn new(
        folder: &str,
        block_size: usize,
        zstd_level: i32,
        checkpoint_frequency: Option<u64>,
        content: bool,
    ) -> PyResult<Self> {
        let opts = docstore::builder::BuilderOptions {
            block_size,
            zstd_level,
            checkpoint_frequency,
        };
        let path = Path::new(folder);
        let builder = if content {
            docstore::builder::DocumentStoreBuilder::new_with_options(path, &opts)
        } else {
            docstore::builder::DocumentStoreBuilder::new_keys_only(path, &opts)
        };
        let builder = builder.map_err(|e| {
            pyo3::exceptions::PyIOError::new_err(format!(
                "Failed to create DocumentStoreBuilder: {}",
                e
            ))
        })?;
        Ok(Self {
            builder: Some(builder),
        })
    }

    /// Add a document. Returns ``True`` if this call triggered an automatic
    /// checkpoint (only possible when ``checkpoint_frequency`` is a positive
    /// integer).
    ///
    /// Args:
    ///     keys: Key values of the document (e.g. ``{"docno": "D1"}``).
    ///     content: Document content (ignored by key-only stores).
    ///     docid: Document number, e.g. the document's id in an index; must
    ///         be larger than the previous ones, and skipped numbers have no
    ///         document. By default, the next number.
    #[pyo3(signature = (keys, content=None, docid=None))]
    fn add(
        &mut self,
        keys: HashMap<String, String>,
        content: Option<&Bound<'_, PyBytes>>,
        docid: Option<u64>,
    ) -> PyResult<bool> {
        let doc = docstore::DocumentData {
            keys,
            content: content.map_or_else(Vec::new, |c| c.as_bytes().to_vec()),
        };
        let builder = self.builder.as_mut().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("Builder already consumed by build()")
        })?;
        match docid {
            Some(docid) => builder.add_with_docid(docid, &doc),
            None => builder.add(&doc),
        }
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{}", e)))
    }

    /// Number of documents added so far (including any restored from a checkpoint).
    fn num_documents(&self) -> PyResult<u64> {
        Ok(self
            .builder
            .as_ref()
            .ok_or_else(|| {
                pyo3::exceptions::PyRuntimeError::new_err("Builder already consumed by build()")
            })?
            .num_documents())
    }

    /// Force a checkpoint now. Only useful when the builder was created with
    /// a non-zero ``checkpoint_frequency``.
    fn checkpoint(&mut self) -> PyResult<()> {
        self.builder
            .as_mut()
            .ok_or_else(|| {
                pyo3::exceptions::PyRuntimeError::new_err("Builder already consumed by build()")
            })?
            .checkpoint()
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{}", e)))
    }

    fn build(&mut self) -> PyResult<()> {
        let builder = self.builder.take().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("Builder already consumed by build()")
        })?;
        builder
            .build()
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{}", e)))
    }
}

#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(name = "DocumentStore", module = "impact_index")]
pub struct PyDocumentStore {
    store: Arc<docstore::store::DocumentStore>,
}

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[pymethods]
impl PyDocumentStore {
    #[staticmethod]
    #[pyo3(signature = (folder, content_access="memory"))]
    fn load(folder: &str, content_access: &str) -> PyResult<Self> {
        let access = match content_access {
            "memory" => docstore::store::ContentAccess::Memory,
            "mmap" => docstore::store::ContentAccess::Mmap,
            "disk" => docstore::store::ContentAccess::Disk,
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Unknown content_access '{}', expected 'memory', 'mmap', or 'disk'",
                    other
                )));
            }
        };
        let store = docstore::store::DocumentStore::load(Path::new(folder), access)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{}", e)))?;
        Ok(Self {
            store: Arc::new(store),
        })
    }

    fn num_documents(&self) -> u64 {
        self.store.num_documents()
    }

    fn key_names(&self) -> Vec<String> {
        self.store.key_names().to_vec()
    }

    /// Whether the store holds the documents' content (``False`` for
    /// key-only stores).
    fn has_content(&self) -> bool {
        self.store.has_content()
    }

    /// Values of the key ``key_name`` for the given document numbers
    /// (``None`` if there is no such document, or it has no such key).
    fn get_keys(&self, key_name: &str, doc_numbers: Vec<u64>) -> PyResult<Vec<Option<String>>> {
        self.store
            .get_keys(key_name, &doc_numbers)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{}", e)))
    }

    /// Document numbers of the given values of the key ``key_name``
    /// (``None`` if not found).
    fn get_numbers(&self, key_name: &str, key_values: Vec<String>) -> PyResult<Vec<Option<u64>>> {
        let refs: Vec<&str> = key_values.iter().map(|s| s.as_str()).collect();
        self.store
            .get_numbers(key_name, &refs)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{}", e)))
    }

    fn get_by_number(&self, doc_numbers: Vec<u64>) -> PyResult<Vec<PyDocument>> {
        let docs = self
            .store
            .get_by_number(&doc_numbers)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{}", e)))?;
        Ok(docs.into_iter().map(|d| PyDocument { inner: d }).collect())
    }

    fn get_by_key(
        &self,
        key_name: &str,
        key_values: Vec<String>,
    ) -> PyResult<Vec<Option<PyDocument>>> {
        let refs: Vec<&str> = key_values.iter().map(|s| s.as_str()).collect();
        let docs = self
            .store
            .get_by_key(key_name, &refs)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{}", e)))?;
        Ok(docs
            .into_iter()
            .map(|opt| opt.map(|d| PyDocument { inner: d }))
            .collect())
    }

    fn aio_get_by_number<'a>(
        &self,
        py: Python<'a>,
        doc_numbers: Vec<u64>,
    ) -> PyResult<Bound<'a, PyAny>> {
        let store = self.store.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let docs = task::spawn_blocking(move || {
                store.get_by_number(&doc_numbers).map_err(|e| e.to_string())
            })
            .await
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{}", e)))?
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e))?;
            let v: Vec<PyDocument> = docs.into_iter().map(|d| PyDocument { inner: d }).collect();
            Ok(v)
        })
    }

    fn aio_get_by_key<'a>(
        &self,
        py: Python<'a>,
        key_name: String,
        key_values: Vec<String>,
    ) -> PyResult<Bound<'a, PyAny>> {
        let store = self.store.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let docs = task::spawn_blocking(move || {
                let refs: Vec<&str> = key_values.iter().map(|s| s.as_str()).collect();
                store
                    .get_by_key(&key_name, &refs)
                    .map_err(|e| e.to_string())
            })
            .await
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{}", e)))?
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e))?;
            let v: Vec<Option<PyDocument>> = docs
                .into_iter()
                .map(|opt| opt.map(|d| PyDocument { inner: d }))
                .collect();
            Ok(v)
        })
    }
}

// --- BM25 / Scoring Python bindings ---

/// Document metadata (document lengths) for use with scoring models.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(name = "DocMetadata", module = "impact_index")]
pub struct PyDocMetadata {
    inner: Arc<DocMetadata>,
}

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[pymethods]
impl PyDocMetadata {
    #[staticmethod]
    fn load(folder: &str) -> PyResult<Self> {
        let meta = DocMetadata::load(std::path::Path::new(folder)).map_err(|e| {
            pyo3::exceptions::PyIOError::new_err(format!("Failed to load DocMetadata: {}", e))
        })?;
        Ok(Self {
            inner: Arc::new(meta),
        })
    }

    fn num_docs(&self) -> u64 {
        self.inner.num_docs()
    }

    fn avg_dl(&self) -> f32 {
        self.inner.avg_dl()
    }

    fn min_dl(&self) -> u32 {
        self.inner.min_dl()
    }

    #[staticmethod]
    fn copy_files(src: &str, dst: &str) -> PyResult<()> {
        DocMetadata::copy_files(Path::new(src), Path::new(dst)).map_err(|e| {
            pyo3::exceptions::PyIOError::new_err(format!(
                "Failed to copy doc metadata files: {}",
                e
            ))
        })
    }
}

/// BM25 scoring model.
///
/// `variant` selects the IDF formula:
///
/// - `"bm25"` (default): the original Robertson/Sparck-Jones formula
///   `ln((N - df + 0.5) / (df + 0.5))`, floored so very common terms don't
///   get a negative weight. Matches PISA and Terrier.
/// - `"lucene"`: Lucene's `BM25Similarity.idf`,
///   `ln(1 + (N - df + 0.5) / (df + 0.5))`. Matches Pyserini/Anserini.
///
/// `k3` sets query-term saturation. `None` (default) makes query weights
/// linear, as in Lucene and PISA. With a value (Terrier uses 8), weights
/// are first divided by the query's largest weight, then mapped to
/// `(k3 + 1) * w / (k3 + w)`, as Terrier 5's BM25 does. This applies to
/// repeated query terms and to `#combine` weights.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(name = "BM25Scoring", module = "impact_index")]
pub struct PyBM25Scoring {
    k1: f32,
    b: f32,
    variant: Bm25IdfVariant,
    k3: Option<f32>,
}

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[pymethods]
impl PyBM25Scoring {
    #[new]
    #[pyo3(signature = (k1=1.2, b=0.75, variant="bm25", k3=None))]
    fn new(k1: f32, b: f32, variant: &str, k3: Option<f32>) -> PyResult<Self> {
        let variant = match variant {
            "bm25" => Bm25IdfVariant::Bm25,
            "lucene" => Bm25IdfVariant::Lucene,
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Unknown BM25 idf variant {:?}: must be \"bm25\" or \"lucene\"",
                    other
                )))
            }
        };
        Ok(Self { k1, b, variant, k3 })
    }
}

/// A scored index that applies a scoring model to raw postings.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(name = "ScoredIndex", extends = PyIndexView, module = "impact_index")]
pub struct PyScoredIndex {
    index: Arc<Box<dyn SparseIndex>>,
}

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[pymethods]
impl PyScoredIndex {
    /// Search using the WAND algorithm (GIL released).
    fn search_wand(
        &self,
        py: Python<'_>,
        py_query: &Bound<'_, PyDict>,
        top_k: usize,
    ) -> PyResult<Vec<PyScoredDocument>> {
        search_py(py, &**self.index, py_query, top_k, search_wand)
    }

    /// Search using the MaxScore algorithm (GIL released).
    fn search_maxscore(
        &self,
        py: Python<'_>,
        py_query: &Bound<'_, PyDict>,
        top_k: usize,
    ) -> PyResult<Vec<PyScoredDocument>> {
        search_py(py, &**self.index, py_query, top_k, maxscore_default)
    }

    /// Search a batch of queries with WAND, in parallel on a Rust thread
    /// pool with the GIL released. Returns one result list per query, in
    /// the order of ``queries``.
    fn search_wand_many(
        &self,
        py: Python<'_>,
        queries: Vec<HashMap<usize, ImpactValue>>,
        top_k: usize,
    ) -> PyResult<Vec<Vec<PyScoredDocument>>> {
        search_many_py(py, &**self.index, queries, top_k, search_wand)
    }

    /// Search a batch of queries with MaxScore (see ``search_wand_many``).
    fn search_maxscore_many(
        &self,
        py: Python<'_>,
        queries: Vec<HashMap<usize, ImpactValue>>,
        top_k: usize,
    ) -> PyResult<Vec<Vec<PyScoredDocument>>> {
        search_many_py(py, &**self.index, queries, top_k, maxscore_default)
    }

    /// Async version of search_wand.
    fn aio_search_wand<'a>(
        &self,
        py: Python<'a>,
        py_query: &Bound<'_, PyDict>,
        top_k: usize,
    ) -> PyResult<Bound<'a, PyAny>> {
        aio_search_py(py, self.index.clone(), py_query, top_k, search_wand)
    }

    /// Async version of search_maxscore.
    fn aio_search_maxscore<'a>(
        &self,
        py: Python<'a>,
        py_query: &Bound<'_, PyDict>,
        top_k: usize,
    ) -> PyResult<Bound<'a, PyAny>> {
        aio_search_py(py, self.index.clone(), py_query, top_k, maxscore_default)
    }

    /// Search using WAND over a structured (matchop-style) query. See
    /// ``Index.search_wand_query`` for the accepted ``query`` forms.
    fn search_wand_query(
        &self,
        py: Python<'_>,
        query: &Bound<'_, PyAny>,
        top_k: usize,
    ) -> PyResult<Py<PyAny>> {
        let node = query_node_from_py(query, &**self.index)?;
        let results =
            query::search_wand_query(&**self.index, &node, top_k).map_err(map_query_error)?;
        let v: Vec<PyScoredDocument> = results
            .into_iter()
            .map(|r| PyScoredDocument {
                docid: r.docid,
                score: r.score,
            })
            .collect();
        Ok(pyo3::IntoPyObject::into_pyobject(v, py)?.into())
    }

    /// Search using MaxScore over a structured (matchop-style) query. See
    /// ``Index.search_wand_query`` for the accepted ``query`` forms.
    fn search_maxscore_query(
        &self,
        py: Python<'_>,
        query: &Bound<'_, PyAny>,
        top_k: usize,
    ) -> PyResult<Py<PyAny>> {
        let node = query_node_from_py(query, &**self.index)?;
        let options = MaxScoreOptions::default();
        let results = query::search_maxscore_query(&**self.index, &node, top_k, options)
            .map_err(map_query_error)?;
        let v: Vec<PyScoredDocument> = results
            .into_iter()
            .map(|r| PyScoredDocument {
                docid: r.docid,
                score: r.score,
            })
            .collect();
        Ok(pyo3::IntoPyObject::into_pyobject(v, py)?.into())
    }

    /// Search a batch of structured queries with WAND, in parallel on a
    /// Rust thread pool with the GIL released. See
    /// ``Index.search_wand_query_many``.
    fn search_wand_query_many(
        &self,
        py: Python<'_>,
        queries: Vec<Bound<'_, PyAny>>,
        top_k: usize,
    ) -> PyResult<Vec<Vec<PyScoredDocument>>> {
        search_query_many_py(py, &**self.index, queries, top_k, query::search_wand_query)
    }

    /// Search a batch of structured queries with MaxScore (see
    /// ``search_wand_query_many``).
    fn search_maxscore_query_many(
        &self,
        py: Python<'_>,
        queries: Vec<Bound<'_, PyAny>>,
        top_k: usize,
    ) -> PyResult<Vec<Vec<PyScoredDocument>>> {
        search_query_many_py(py, &**self.index, queries, top_k, query_maxscore_default)
    }

    /// Search using MaxScore, skipping filtered documents. See
    /// ``Index.search_maxscore_filtered``.
    #[pyo3(signature = (py_query, top_k, deleted=None, allowed=None))]
    fn search_maxscore_filtered(
        &self,
        py: Python<'_>,
        py_query: &Bound<'_, PyDict>,
        top_k: usize,
        deleted: Option<&Bound<'_, PyAny>>,
        allowed: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<PyScoredDocument>> {
        filtered_search_py(py, &**self.index, py_query, top_k, deleted, allowed, false)
    }

    /// Search using WAND, skipping filtered documents. See
    /// ``Index.search_maxscore_filtered``.
    #[pyo3(signature = (py_query, top_k, deleted=None, allowed=None))]
    fn search_wand_filtered(
        &self,
        py: Python<'_>,
        py_query: &Bound<'_, PyDict>,
        top_k: usize,
        deleted: Option<&Bound<'_, PyAny>>,
        allowed: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<PyScoredDocument>> {
        filtered_search_py(py, &**self.index, py_query, top_k, deleted, allowed, true)
    }
}

/// A document of a ``SegmentedIndex`` search result.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(name = "SegmentScoredDocument", module = "impact_index")]
pub struct PySegmentScoredDocument {
    /// Position of the segment in the list given to ``SegmentedIndex``.
    #[pyo3(get)]
    segment: usize,

    /// Document identifier within that segment.
    #[pyo3(get)]
    docid: DocId,

    /// The relevance score.
    #[pyo3(get)]
    score: ImpactValue,
}

/// Several indices (segments of one collection) searched as one.
///
/// Each segment is searched with its own top-k, skipping its deleted
/// documents, and the results are merged into a global top-k. Scores must
/// be comparable across segments: compress them with a common
/// ``quantization`` range (a fixed ``(min, max)`` or the first segment's
/// ``quantizer()``). Which segments exist, and their tombstones, are the
/// caller's to keep.
///
/// Example:
///
/// ```python,ignore
/// segments = impact_index.SegmentedIndex([seg0, seg1])
/// hits = segments.search({42: 1.5}, top_k=10, deleted=[tomb0, None])
/// for hit in hits:
///     print(hit.segment, hit.docid, hit.score)
/// ```
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(name = "SegmentedIndex", module = "impact_index")]
pub struct PySegmentedIndex {
    segments: Vec<Arc<Box<dyn SparseIndex>>>,
    sizes: Vec<usize>,
}

/// One optional filter per segment (`None`, or a list with one entry per
/// segment, each `None` or a doc set).
fn segment_doc_sets(
    arg: Option<&Bound<'_, PyAny>>,
    n: usize,
    name: &str,
) -> PyResult<Vec<Option<DocBitSet>>> {
    let Some(arg) = arg else {
        return Ok(vec![None; n]);
    };
    let items: Vec<Bound<'_, PyAny>> = arg.extract()?;
    if items.len() != n {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{name}: expected one entry per segment ({n}), got {}",
            items.len()
        )));
    }
    items
        .iter()
        .map(|x| {
            if x.is_none() {
                Ok(None)
            } else {
                doc_set_from_py(x).map(Some)
            }
        })
        .collect()
}

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[pymethods]
impl PySegmentedIndex {
    /// Args:
    ///     segments: ``Index`` or ``ScoredIndex`` objects.
    #[new]
    fn new(py: Python<'_>, segments: Vec<Bound<'_, PyAny>>) -> PyResult<Self> {
        let segments = segments
            .iter()
            .map(|s| {
                if let Ok(index) = s.extract::<PyRef<PySparseIndex>>() {
                    Ok(index.index.clone())
                } else if let Ok(index) = s.extract::<PyRef<PyScoredIndex>>() {
                    Ok(index.index.clone())
                } else {
                    Err(pyo3::exceptions::PyTypeError::new_err(
                        "segments must be Index or ScoredIndex objects",
                    ))
                }
            })
            .collect::<PyResult<Vec<_>>>()?;
        let sizes = py.detach(|| segments.iter().map(|s| segment_size(&***s)).collect());
        Ok(Self { segments, sizes })
    }

    fn __len__(&self) -> usize {
        self.segments.len()
    }

    /// Top-k documents over all segments, by decreasing score.
    ///
    /// Args:
    ///     py_query: Map from term index to query weight.
    ///     top_k: Number of documents to return.
    ///     deleted: One entry per segment: ``None``, or the segment's
    ///         deleted documents (numpy boolean mask or sequence of docids).
    ///     allowed: One entry per segment: ``None``, or the only documents
    ///         that segment may return (same forms).
    ///     algorithm: ``"maxscore"`` (default) or ``"wand"``.
    ///     share_threshold: Pass the global k-th score found so far to the
    ///         next segment (searched largest first), so that small
    ///         segments prune harder. Results are the same either way, up
    ///         to ties at the k-th score.
    #[pyo3(signature = (py_query, top_k, deleted=None, allowed=None, algorithm="maxscore", share_threshold=true))]
    fn search(
        &self,
        py: Python<'_>,
        py_query: &Bound<'_, PyDict>,
        top_k: usize,
        deleted: Option<&Bound<'_, PyAny>>,
        allowed: Option<&Bound<'_, PyAny>>,
        algorithm: &str,
        share_threshold: bool,
    ) -> PyResult<Vec<PySegmentScoredDocument>> {
        let query: HashMap<usize, ImpactValue> = py_query.extract()?;
        let algorithm = match algorithm {
            "maxscore" => SegmentAlgorithm::MaxScore(MaxScoreOptions::default()),
            "wand" => SegmentAlgorithm::Wand,
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "unknown algorithm {other:?} (expected \"maxscore\" or \"wand\")"
                )))
            }
        };
        let n = self.segments.len();
        let filters: Vec<DocSetFilter> = segment_doc_sets(deleted, n, "deleted")?
            .into_iter()
            .zip(segment_doc_sets(allowed, n, "allowed")?)
            .map(|(deleted, allowed)| DocSetFilter { deleted, allowed })
            .collect();

        let results = py.detach(|| {
            let segments = self
                .segments
                .iter()
                .zip(filters)
                .map(|(index, filter)| Segment {
                    index: &***index,
                    filter,
                })
                .collect();
            let mut search = SegmentedSearch::with_sizes(segments, &self.sizes);
            search.algorithm = algorithm;
            search.share_threshold = share_threshold;
            search.search(&query, top_k)
        });
        Ok(results
            .into_iter()
            .map(|r| PySegmentScoredDocument {
                segment: r.segment,
                docid: r.docid,
                score: r.score,
            })
            .collect())
    }
}

/// Bag-of-words index builder for traditional IR (BM25, TF-IDF, etc.).
///
/// Example:
///
/// ```python,ignore
/// builder = impact_index.BOWIndexBuilder("/path/to/index", dtype="int32")
/// builder.add(0, terms, tf_values)
/// index, doc_meta = builder.build(in_memory=True)
/// scored = index.with_scoring(impact_index.BM25Scoring(), doc_meta)
/// results = scored.search_wand(query, top_k=10)
/// ```
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(name = "BOWIndexBuilder", module = "impact_index")]
pub struct PyBOWIndexBuilder {
    inner: Arc<Mutex<Option<BOWBuilderEnum>>>,
    /// Mirrors `options.positions`; gates `add()` (see [`PyBOWIndexBuilder::add`]).
    positions: bool,
}

enum BOWBuilderEnum {
    I32(BOWIndexBuilder<i32>),
    I64(BOWIndexBuilder<i64>),
    F32(BOWIndexBuilder<f32>),
}

// gen_stub_pymethods skipped: PyArray1<usize> not supported
// https://github.com/Jij-Inc/pyo3-stub-gen/issues/97
// gen_stub_pymethods skipped: (Self, Parent) return in #[new] unsupported
/// Text analyzer replicating the Lucene analyzer Anserini/Pyserini uses for a
/// (non-English) language, see `crate::vocab::lucene`
fn lucene_analyzer(
    lang: &str,
    stop_words: Option<&Bound<'_, PyAny>>,
    dictionary: Option<&str>,
    position_gaps: bool,
) -> PyResult<TextAnalyzer> {
    use crate::vocab::analyzer::{AnalyzerConfig, StopWordFilterMode, Tokenizer};
    use crate::vocab::lucene::{LuceneChain, LuceneLanguage, LuceneStemmer};
    let language = LuceneLanguage::resolve(lang)
        .map_err(pyo3::exceptions::PyValueError::new_err)?
        .expect("not English");
    let chain = LuceneChain::load(language, dictionary)
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
    let defaults = || -> Vec<String> {
        language
            .default_stop_words(lang)
            .into_iter()
            .map(String::from)
            .collect()
    };
    // Stop words: the analyzer's (default or True), none (False), or a list
    let words: Vec<String> = match stop_words {
        None => defaults(),
        Some(obj) => match obj.extract::<bool>() {
            Ok(true) => defaults(),
            Ok(false) => Vec::new(),
            Err(_) => obj.extract::<Vec<String>>().map_err(|_| {
                pyo3::exceptions::PyTypeError::new_err(
                    "with pipeline=\"pyserini\", stop_words must be a bool or a list of strings",
                )
            })?,
        },
    };
    let refs: Vec<&str> = words.iter().map(|w| w.as_str()).collect();
    let stemmer = Box::new(LuceneStemmer::new(language));
    let mut analyzer = if refs.is_empty() {
        TextAnalyzer::new(stemmer)
    } else {
        TextAnalyzer::with_stop_words(stemmer, &refs)
    };
    // Lucene's StopFilter: one check, before the filters that follow it
    analyzer.set_stop_words_filter_mode(StopWordFilterMode::PreStem);
    let dictionary_path = chain.dictionary_path();
    analyzer.set_lucene_chain(chain);
    analyzer.set_config(AnalyzerConfig {
        stemmer: "lucene".to_string(),
        language: lang.to_string(),
        stop_words: !words.is_empty(),
        stop_words_list: words,
        stop_words_family: None,
        stop_words_filter_mode: StopWordFilterMode::PreStem,
        query_stop_words_list: Vec::new(),
        english_possessive_filter: false,
        tokenizer: Tokenizer::Lucene,
        position_gaps,
        dictionary: dictionary_path,
    });
    Ok(analyzer)
}

impl PyBOWIndexBuilder {
    fn from_analyzer(
        path: &Path,
        builder_options: &BuilderOptions,
        dtype_str: &str,
        analyzer: Option<TextAnalyzer>,
        positions: bool,
    ) -> PyResult<Self> {
        let builder_options = builder_options.clone();
        let inner = match (dtype_str, analyzer) {
            ("int32" | "i32", None) => {
                BOWBuilderEnum::I32(BOWIndexBuilder::new(path, &builder_options))
            }
            ("int32" | "i32", Some(a)) => {
                BOWBuilderEnum::I32(BOWIndexBuilder::with_analyzer(path, &builder_options, a))
            }
            ("int64" | "i64", None) => {
                BOWBuilderEnum::I64(BOWIndexBuilder::new(path, &builder_options))
            }
            ("int64" | "i64", Some(a)) => {
                BOWBuilderEnum::I64(BOWIndexBuilder::with_analyzer(path, &builder_options, a))
            }
            ("float32" | "f32", None) => {
                BOWBuilderEnum::F32(BOWIndexBuilder::new(path, &builder_options))
            }
            ("float32" | "f32", Some(a)) => {
                BOWBuilderEnum::F32(BOWIndexBuilder::with_analyzer(path, &builder_options, a))
            }
            (other, _) => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Unknown dtype '{}' for BOWIndexBuilder, expected int32, int64, or float32",
                    other
                )));
            }
        };

        Ok(Self {
            inner: Arc::new(Mutex::new(Some(inner))),
            positions,
        })
    }
}

#[pymethods]
impl PyBOWIndexBuilder {
    /// Create a new BOWIndexBuilder.
    ///
    /// Args:
    ///     folder: Directory to store the index.
    ///     options: Builder options (block size, checkpoint frequency).
    ///     dtype: Data type for term frequencies ("int32", "int64", "float32").
    ///     pipeline: The only place a reference system's own tokenizer,
    ///         stop-word-filter timing, and default stemmer/stop-word-list
    ///         are all selected together, as that system actually implements
    ///         them:
    ///         - ``"pyserini"`` (default) matches Lucene/Pyserini
    ///           (``LuceneEnglish`` tokenizer, Lucene's ~33-word list,
    ///           checked pre-stem, Porter stemmer). For other languages,
    ///           the Lucene analyzer Anserini uses for ``-language``
    ///           (e.g. ``FrenchAnalyzer``, ``CJKAnalyzer`` for Chinese,
    ///           ``WhitespaceAnalyzer`` for Swahili) with its default stop
    ///           words, unless ``stemmer`` or ``tokenizer`` is given.
    ///         - ``"terrier"`` matches real Terrier 5's own behavior:
    ///           PISA's tokenizer (see ``Tokenizer.pisa_english`` -- the
    ///           closest available approximation to Terrier 5's own Java
    ///           tokenizer, not independently verified), Terrier's
    ///           ~730-word list checked pre-stem against the raw list
    ///           (Terrier 5's default ``termpipelines=Stopwords,``
    ///           ``PorterStemmer``, verified against a real Terrier 5
    ///           index), and Snowball/Porter2 (PISA's stemmer -- real
    ///           Terrier 5 itself uses classic Porter; pass
    ///           ``stemmer="porter"`` to match that instead).
    ///         - ``"terrier-pisa"`` instead matches PISA's own index, as
    ///           built by the ``pyterrier_pisa`` wrapper commonly used to
    ///           compare against it: same tokenizer and stemmer as
    ///           ``"terrier"``, but nothing is filtered at index time --
    ///           that wrapper never removes stop words from what it
    ///           stores, regardless of its own settings. Its own query
    ///           processing does exclude them, though, so this pipeline's
    ///           queries still drop Terrier's ~730-word list (fixed by
    ///           this pipeline choice alone, not affected by an explicit
    ///           ``stop_words=`` override -- that only changes what gets
    ///           indexed). Use this pipeline (not ``"terrier"``) when
    ///           comparing directly against a PISA index built that way;
    ///           the two trade off fidelity to one reference system
    ///           against the other and can't both be matched by the same
    ///           build.
    ///         Everything else (``stemmer``, ``stop_words``, ``language``)
    ///         composes freely on top: an explicit value overrides just
    ///         that piece of the pipeline's defaults, e.g.
    ///         ``pipeline="terrier", stemmer="porter"`` keeps Terrier's
    ///         tokenizer/stop-word timing/list but swaps in the Porter
    ///         stemmer.
    ///     stemmer: Stemmer to use ("snowball", "porter", "none" for text
    ///         analysis without stemming, or None for no text analysis at
    ///         all, i.e. terms given to ``add``). Defaults to the pipeline's
    ///         own stemmer.
    ///     language: Language for the stemmer, stop words and default
    ///         tokenizer, as a name or ISO 639-1 code (default: "english").
    ///     stop_words: Stop words to filter. One of:
    ///         - a list of strings (used verbatim);
    ///         - ``False`` for no stop words;
    ///         - ``True`` (alias for ``"lucene"``, for backward compatibility);
    ///         - ``"lucene"`` or ``"terrier"`` (case-insensitive) to use the
    ///           built-in list for that family and ``language``. Terrier only
    ///           ships a stop word list for English; other languages are
    ///           Lucene-only.
    ///         - ``None`` for no stop words -- *unless* ``pipeline`` is
    ///           also set, in which case ``None`` means "use that
    ///           pipeline's own default list" (Python can't tell an
    ///           omitted argument from an explicit ``None`` here, and
    ///           ``pipeline``'s whole point is to supply defaults for
    ///           omitted arguments). Pass ``stop_words=[]`` instead of
    ///           ``None`` to explicitly get no stop words while still
    ///           using a pipeline's tokenizer/stemmer/timing.
    ///     positions: Store token positions alongside postings, enabling
    ///         phrase (``#1``) / window (``#uwN``) structured queries later
    ///         (``search_wand_query``/``search_maxscore_query``). Opt-in:
    ///         positions cost extra disk and are read lazily, so queries
    ///         without positional operators pay nothing. Overrides
    ///         ``options.positions`` when both are given.
    ///     position_gaps: Whether stop words removed at index time leave a
    ///         gap in token positions. ``True`` (Lucene): ``#1(new york)``
    ///         does not match "new of york". ``False`` (Terrier 5):
    ///         positions only count kept tokens, so it does -- consistent
    ///         with matchop queries dropping stop words inside ``#1``/
    ///         ``#uwN``. Default: ``False`` for the ``"terrier"`` and
    ///         ``"terrier-pisa"`` pipelines, ``True`` otherwise. Only
    ///         matters with ``positions=True``.
    ///     tokenizer: Word splitting: ``"standard"`` (UAX#29),
    ///         ``"lucene-english"`` (UAX#29 + possessive removal),
    ///         ``"pisa-english"``, or ``"icu"`` (UAX#29 + dictionary-based
    ///         segmentation of Chinese, Japanese, Thai, Lao, Khmer and
    ///         Burmese). Defaults to the pipeline's tokenizer for English,
    ///         ``"lucene-english"`` for English without pipeline, ``"icu"``
    ///         for the languages above and ``"standard"`` otherwise.
    ///     dictionary: Directory of the morphological dictionary needed by
    ///         ``pipeline="pyserini"`` for Japanese (``ipadic``) and Korean
    ///         (``ko-dic``); downloaded into the cache if not given (see
    ///         ``download_dictionary``).
    #[new]
    #[pyo3(signature = (folder, options=None, dtype=None, pipeline=None, stemmer=None, language=None, stop_words=None, positions=false, position_gaps=None, tokenizer=None, dictionary=None))]
    fn new(
        folder: &str,
        options: Option<&PyBuilderOptions>,
        dtype: Option<&str>,
        pipeline: Option<&str>,
        stemmer: Option<&str>,
        language: Option<&str>,
        stop_words: Option<&Bound<'_, PyAny>>,
        positions: bool,
        position_gaps: Option<bool>,
        tokenizer: Option<&str>,
        dictionary: Option<&str>,
    ) -> PyResult<Self> {
        let mut builder_options = match options {
            Some(o) => o.0.clone(),
            None => BuilderOptions::default(),
        };
        builder_options.positions = positions;
        let path = Path::new(folder);
        let dtype_str = dtype.unwrap_or("int32");
        let lang_name = crate::vocab::language::normalize_language(language.unwrap_or("english"));
        let lang = lang_name.as_str();
        let explicit_tokenizer = tokenizer
            .map(|t| {
                t.parse::<crate::vocab::analyzer::Tokenizer>()
                    .map_err(pyo3::exceptions::PyValueError::new_err)
            })
            .transpose()?;

        // `pipeline` is the *only* knob that names another IR system: it
        // bundles that system's own tokenizer, stop-word-filter timing, and
        // default stemmer/stop-word family in one place. `stemmer` and
        // `stop_words`, if given explicitly, override just their own piece
        // of the bundle -- see the constructor doc comment.
        struct PipelineDefaults {
            stemmer: &'static str,
            tokenizer: crate::vocab::analyzer::Tokenizer,
            // `None` means "no stop words at all" -- used by `"terrier-pisa"`,
            // see its arm below.
            stop_words_family: Option<crate::vocab::stopwords::StopWordFamily>,
            filter_mode: crate::vocab::analyzer::StopWordFilterMode,
            // Extra stop words checked only at query time, never at index
            // time -- see `TextAnalyzer::query_stop_words`. `None` for every
            // pipeline except `"terrier-pisa"`.
            query_only_stop_words_family: Option<crate::vocab::stopwords::StopWordFamily>,
            // Whether index-time stop word removal leaves position gaps
            // (`AnalyzerConfig::position_gaps`): Lucene does, Terrier 5
            // doesn't.
            position_gaps: bool,
        }
        let pipeline_defaults = pipeline
            .map(|name| match name.to_lowercase().as_str() {
                "pyserini" => Ok(PipelineDefaults {
                    stemmer: "porter",
                    tokenizer: crate::vocab::analyzer::Tokenizer::LuceneEnglish,
                    stop_words_family: Some(crate::vocab::stopwords::StopWordFamily::Lucene),
                    filter_mode: crate::vocab::analyzer::StopWordFilterMode::PreStem,
                    position_gaps: true,
                    query_only_stop_words_family: None,
                }),
                "terrier" => Ok(PipelineDefaults {
                    stemmer: "snowball",
                    tokenizer: crate::vocab::analyzer::Tokenizer::PisaEnglish,
                    stop_words_family: Some(crate::vocab::stopwords::StopWordFamily::Terrier),
                    // Real Terrier's default termpipeline is
                    // `Stopwords,PorterStemmer` -- stopwords are filtered
                    // BEFORE stemming, against the unstemmed word list (e.g.
                    // "because" is dropped outright, not stemmed to "becaus"
                    // first). Verified by dumping an isolated Terrier 5
                    // lexicon directly. PostStem was the wrong timing.
                    filter_mode: crate::vocab::analyzer::StopWordFilterMode::PreStem,
                    position_gaps: false,
                    query_only_stop_words_family: None,
                }),
                "terrier-pisa" => Ok(PipelineDefaults {
                    stemmer: "snowball",
                    tokenizer: crate::vocab::analyzer::Tokenizer::PisaEnglish,
                    // No stop words at INDEX time: PISA's own index, as
                    // built by the `pyterrier_pisa` wrapper commonly used
                    // to compare against it, never filters stop words from
                    // what it stores, regardless of its own `stops=`
                    // setting ("the" ends up indexed in ~87% of MS MARCO
                    // passages). But its own query processing *does*
                    // exclude them (verified: querying it with only stop
                    // words returns no results) -- hence
                    // `query_only_stop_words_family` below, checked only in
                    // `analyze_query`, never in `analyze_doc`. An earlier
                    // version of this pipeline filtered nothing at either
                    // stage, matching the index but not the query side;
                    // that measurably hurt real-query overlap with PISA
                    // (full MS MARCO dev/small query set) versus filtering
                    // the query side too -- those queries are
                    // stopword-heavy, so leaving them in the query let
                    // their small-but-nonzero idf-weighted contributions
                    // perturb rankings PISA never considers (it drops them
                    // from the query outright). `"terrier"` (above) matches
                    // real Terrier 5's actual behavior instead, which filters
                    // both stages -- the two pipelines trade off fidelity
                    // to one reference system against the other; pick the
                    // one whose reference index you're actually comparing
                    // against. filter_mode is moot with an empty index-time
                    // list.
                    stop_words_family: None,
                    filter_mode: crate::vocab::analyzer::StopWordFilterMode::PreStem,
                    position_gaps: false,
                    query_only_stop_words_family: Some(
                        crate::vocab::stopwords::StopWordFamily::Terrier,
                    ),
                }),
                other => Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Unknown pipeline '{}', expected 'pyserini', 'terrier', or 'terrier-pisa'",
                    other
                ))),
            })
            .transpose()?;

        let explicit_stemmer = stemmer;
        let stemmer = stemmer.or_else(|| pipeline_defaults.as_ref().map(|pd| pd.stemmer));
        let position_gaps = position_gaps
            .or_else(|| pipeline_defaults.as_ref().map(|pd| pd.position_gaps))
            .unwrap_or(true);

        // Pyserini for another language than English: the Lucene analyzer
        // Anserini uses for it (unless a stemmer or tokenizer is given)
        let is_pyserini = pipeline.is_some_and(|p| p.eq_ignore_ascii_case("pyserini"));
        if is_pyserini
            && lang != "english"
            && explicit_stemmer.is_none()
            && explicit_tokenizer.is_none()
        {
            let analyzer = lucene_analyzer(lang, stop_words, dictionary, position_gaps)?;
            return Self::from_analyzer(
                path,
                &builder_options,
                dtype_str,
                Some(analyzer),
                positions,
            );
        }

        // Resolve stop words: True/"lucene"/"terrier" = built-in family list,
        // list = explicit, None = no stop words (or, with a `pipeline`, that
        // pipeline's own default list). `resolved_family` is kept alongside
        // the resolved words purely so it can be persisted in
        // `AnalyzerConfig` for introspection -- reload always uses the exact
        // words in `resolved_stop_words`/`stop_words_list`, never the family
        // alone (see the `AnalyzerConfig::stop_words_family` doc comment).
        let mut resolved_family: Option<crate::vocab::stopwords::StopWordFamily> = None;
        let resolved_stop_words: Vec<String> = match stop_words {
            None if pipeline_defaults.is_some() => {
                match pipeline_defaults.as_ref().unwrap().stop_words_family {
                    Some(family) => {
                        resolved_family = Some(family);
                        crate::vocab::stopwords::get_stop_words_for_family(lang, family)
                            .ok_or_else(|| {
                                pyo3::exceptions::PyValueError::new_err(format!(
                                    "No built-in {} stop words for language '{}'",
                                    family, lang
                                ))
                            })?
                            .into_iter()
                            .map(|s| s.to_string())
                            .collect()
                    }
                    // `"terrier-pisa"`: no stop words at all by design.
                    None => Vec::new(),
                }
            }
            // False: no stop words
            Some(obj) if matches!(obj.extract::<bool>(), Ok(false)) => Vec::new(),
            Some(obj) => {
                if let Ok(true) = obj.extract::<bool>() {
                    // True: alias for "lucene", by design -- this is the
                    // back-compat path and must always mean Lucene.
                    resolved_family = Some(crate::vocab::stopwords::StopWordFamily::Lucene);
                    crate::vocab::stopwords::get_stop_words(lang)
                        .ok_or_else(|| {
                            pyo3::exceptions::PyValueError::new_err(format!(
                                "No built-in stop words for language '{}'",
                                lang
                            ))
                        })?
                        .into_iter()
                        .map(|s| s.to_string())
                        .collect()
                } else if let Ok(family_str) = obj.extract::<String>() {
                    let family = crate::vocab::stopwords::StopWordFamily::from_str(&family_str)
                        .map_err(pyo3::exceptions::PyValueError::new_err)?;
                    resolved_family = Some(family);
                    crate::vocab::stopwords::get_stop_words_for_family(lang, family)
                        .ok_or_else(|| {
                            pyo3::exceptions::PyValueError::new_err(format!(
                                "No built-in {} stop words for language '{}'",
                                family, lang
                            ))
                        })?
                        .into_iter()
                        .map(|s| s.to_string())
                        .collect()
                } else if let Ok(list) = obj.extract::<Vec<String>>() {
                    list
                } else {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "stop_words must be True, 'lucene', 'terrier', a list of strings, or None",
                    ));
                }
            }
            None => Vec::new(),
        };

        let stop_word_refs: Vec<&str> = resolved_stop_words.iter().map(|s| s.as_str()).collect();

        // Which pipeline stage(s) stop words are checked at: an explicit
        // `pipeline` always wins (it's checked at the stage *that system*
        // checks it at, regardless of which stop-word list ends up being
        // used); otherwise it follows the requested stop-word family (see
        // `StopWordFilterMode` docs): Lucene = pre-stem only, Terrier =
        // pre-stem only too (real Terrier's default termpipeline is
        // `Stopwords,PorterStemmer` -- stopwords before stemming, verified
        // by dumping an isolated Terrier 5 lexicon directly), no family
        // (custom list, or no stop words at all) = both, preserving
        // pre-existing behavior for callers not using a preset.
        let filter_mode = match (&pipeline_defaults, resolved_family) {
            (Some(pd), _) => pd.filter_mode,
            (None, Some(crate::vocab::stopwords::StopWordFamily::Lucene)) => {
                crate::vocab::analyzer::StopWordFilterMode::PreStem
            }
            (None, Some(crate::vocab::stopwords::StopWordFamily::Terrier)) => {
                crate::vocab::analyzer::StopWordFilterMode::PreStem
            }
            (None, None) => crate::vocab::analyzer::StopWordFilterMode::Both,
        };

        // Query-only stop words (never applied at index time): fixed by
        // `pipeline` alone, not by `stop_words=` -- it approximates a
        // specific reference system's own query-time behavior (currently
        // only `"terrier-pisa"`), not a general user-tunable list.
        let resolved_query_stop_words: Vec<String> = pipeline_defaults
            .as_ref()
            .and_then(|pd| pd.query_only_stop_words_family)
            .map(|family| {
                crate::vocab::stopwords::get_stop_words_for_family(lang, family)
                    .ok_or_else(|| {
                        pyo3::exceptions::PyValueError::new_err(format!(
                            "No built-in {} stop words for language '{}'",
                            family, lang
                        ))
                    })
                    .map(|words| words.into_iter().map(|s| s.to_string()).collect())
            })
            .transpose()?
            .unwrap_or_default();
        let query_stop_word_refs: Vec<&str> = resolved_query_stop_words
            .iter()
            .map(|s| s.as_str())
            .collect();

        let make_analyzer = |stemmer_name: &str,
                             stemmer_box: Box<dyn crate::vocab::stemmer::Stemmer>,
                             tokenizer: crate::vocab::analyzer::Tokenizer|
         -> PyResult<TextAnalyzer> {
            let mut a = if stop_word_refs.is_empty() {
                TextAnalyzer::new(stemmer_box)
            } else {
                TextAnalyzer::with_stop_words(stemmer_box, &stop_word_refs)
            };
            a.set_stop_words_filter_mode(filter_mode);
            a.set_query_stop_words(&query_stop_word_refs);
            a.set_tokenizer(tokenizer)
                .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
            // Store config for later retrieval. `stop_words_list` preserves
            // the *exact* list used here (not just whether one was given) so
            // `PyTextAnalyzer::from_index` can reconstruct the real custom
            // list at query time instead of substituting the language's
            // built-in default.
            a.set_config(crate::vocab::analyzer::AnalyzerConfig {
                stemmer: stemmer_name.to_string(),
                language: lang.to_string(),
                stop_words: !stop_word_refs.is_empty(),
                stop_words_list: resolved_stop_words.clone(),
                stop_words_family: resolved_family.map(|f| f.as_str().to_string()),
                stop_words_filter_mode: filter_mode,
                query_stop_words_list: resolved_query_stop_words.clone(),
                english_possessive_filter: tokenizer
                    == crate::vocab::analyzer::Tokenizer::LuceneEnglish,
                tokenizer,
                position_gaps,
                dictionary: None,
            });
            Ok(a)
        };

        let is_english = lang == "english";
        // An explicit `tokenizer` always wins. Otherwise, a pipeline's
        // tokenizer is meant for English text (like `LuceneEnglish` already
        // was); other languages fall back to their default tokenizer
        // (`Icu` for languages written without spaces, plain `Standard`
        // splitting otherwise, same as before `pipeline` existed).
        let pipeline_tokenizer = |english_capable: bool| -> crate::vocab::analyzer::Tokenizer {
            use crate::vocab::analyzer::Tokenizer;
            match (explicit_tokenizer, &pipeline_defaults) {
                (Some(t), _) => t,
                (None, Some(pd)) if english_capable => pd.tokenizer,
                (None, None) if english_capable => Tokenizer::LuceneEnglish,
                (None, _) => Tokenizer::default_for_language(lang),
            }
        };

        let analyzer = match stemmer {
            Some("snowball") => {
                let s = SnowballStemmer::new(lang).map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!("Invalid stemmer: {}", e))
                })?;
                Some(make_analyzer(
                    "snowball",
                    Box::new(s),
                    pipeline_tokenizer(is_english),
                )?)
            }
            Some("porter") => Some(make_analyzer(
                "porter",
                Box::new(PorterStemmer::new()),
                pipeline_tokenizer(true),
            )?),
            // An analyzer without stemming, for languages without a
            // stemmer
            Some("none") => Some(make_analyzer(
                "none",
                Box::new(crate::vocab::stemmer::NoStemmer),
                pipeline_tokenizer(is_english),
            )?),
            // No analyzer at all (terms are added with `add`)
            None => None,
            Some(other) => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Unknown stemmer '{}', expected 'snowball', 'porter', 'none', or None",
                    other
                )));
            }
        };

        Self::from_analyzer(path, &builder_options, dtype_str, analyzer, positions)
    }

    fn add(
        &mut self,
        docid: DocId,
        terms: &Bound<'_, PyArray1<TermIndex>>,
        values: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        if self.positions {
            // Mirrors the Rust-layer assert in `BOWIndexBuilder::add` --
            // checked here so Python users get a catchable exception
            // instead of an abort (pyo3 turns panics into exceptions, but
            // this is more direct and matches the message exactly).
            return Err(pyo3::exceptions::PyValueError::new_err(
                "index built with positions=true: use add_with_positions",
            ));
        }

        let py = values.py();
        let np = py.import("numpy")?;
        let values_f32: Bound<'_, PyArray1<f32>> = np
            .call_method1("asarray", (values,))?
            .call_method1("astype", ("float32",))?
            .extract()?;

        let terms_vec: Vec<TermIndex> = unsafe { terms.as_array() }.to_vec();
        let values_vec: Vec<f32> = unsafe { values_f32.as_array() }.to_vec();

        let mut inner = self.inner.blocking_lock();
        let builder = inner.as_mut().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("Builder already consumed by build()")
        })?;

        match builder {
            BOWBuilderEnum::I32(b) => {
                let vals: Vec<i32> = values_vec.iter().map(|&v| v as i32).collect();
                b.add(docid, &terms_vec, &vals)
                    .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{}", e)))
            }
            BOWBuilderEnum::I64(b) => {
                let vals: Vec<i64> = values_vec.iter().map(|&v| v as i64).collect();
                b.add(docid, &terms_vec, &vals)
                    .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{}", e)))
            }
            BOWBuilderEnum::F32(b) => b
                .add(docid, &terms_vec, &values_vec)
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{}", e))),
        }
    }

    /// Add a batch of (docid, text) pairs with parallel text analysis.
    ///
    /// Tokenization and stemming are parallelized using rayon. Much faster
    /// than calling add_text() in a loop from Python.
    ///
    /// Documents must be sorted by ascending docid.
    fn add_texts(&mut self, documents: Vec<(DocId, String)>) -> PyResult<()> {
        let mut inner = self.inner.blocking_lock();
        let builder = inner.as_mut().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("Builder already consumed by build()")
        })?;

        let doc_refs: Vec<(DocId, &str)> =
            documents.iter().map(|(d, t)| (*d, t.as_str())).collect();

        match builder {
            BOWBuilderEnum::I32(b) => b
                .add_texts_batch(&doc_refs)
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{}", e))),
            BOWBuilderEnum::I64(b) => b
                .add_texts_batch(&doc_refs)
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{}", e))),
            BOWBuilderEnum::F32(b) => b
                .add_texts_batch(&doc_refs)
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{}", e))),
        }
    }

    fn add_text(&mut self, docid: DocId, text: &str) -> PyResult<()> {
        let mut inner = self.inner.blocking_lock();
        let builder = inner.as_mut().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("Builder already consumed by build()")
        })?;

        match builder {
            BOWBuilderEnum::I32(b) => b
                .add_text(docid, text)
                .map(|_| ())
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{}", e))),
            BOWBuilderEnum::I64(b) => b
                .add_text(docid, text)
                .map(|_| ())
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{}", e))),
            BOWBuilderEnum::F32(b) => b
                .add_text(docid, text)
                .map(|_| ())
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{}", e))),
        }
    }

    fn analyze_query(&self, text: &str) -> PyResult<HashMap<TermIndex, f32>> {
        let inner = self.inner.blocking_lock();
        let builder = inner.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("Builder already consumed by build()")
        })?;

        match builder {
            BOWBuilderEnum::I32(b) => Ok(b.analyze_query(text)),
            BOWBuilderEnum::I64(b) => Ok(b.analyze_query(text)),
            BOWBuilderEnum::F32(b) => Ok(b.analyze_query(text)),
        }
    }

    fn build(&mut self, py: Python<'_>, in_memory: bool) -> PyResult<Py<PyAny>> {
        let mut inner = self.inner.blocking_lock();
        let builder = inner.take().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("Builder already consumed by build()")
        })?;

        macro_rules! build_bow {
            ($builder:expr) => {{
                let folder = $builder.folder().to_path_buf();
                let (index, _doc_meta) = $builder.build(in_memory).map_err(|e| {
                    pyo3::exceptions::PyRuntimeError::new_err(format!("Build failed: {}", e))
                })?;

                let base = PyClassInitializer::from(PyIndexView {});
                let sub = base.add_subclass(PySparseIndex {
                    index: Arc::new(Box::new(index)),
                    clamped_impacts: None,
                });
                Ok(Py::new(py, sub)?.into_any())
            }};
        }

        match builder {
            BOWBuilderEnum::I32(b) => build_bow!(b),
            BOWBuilderEnum::I64(b) => build_bow!(b),
            BOWBuilderEnum::F32(b) => build_bow!(b),
        }
    }
}

#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(name = "TextAnalyzer", module = "impact_index")]
pub struct PyTextAnalyzer {
    inner: TextAnalyzer,
}

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[pymethods]
impl PyTextAnalyzer {
    /// Load a text analyzer from a built index directory.
    ///
    /// The index directory must contain a `vocab.cbor` file (written by
    /// BOWIndexBuilder.build()).
    ///
    /// Args:
    ///     folder: Path to the index directory
    ///     stemmer: Stemmer to use ("snowball", "porter", or None)
    ///     language: Language for snowball stemmer (default "english")
    ///     stop_words: Stop words list, or None
    #[staticmethod]
    #[pyo3(signature = (folder, stemmer=None, language=None, stop_words=None))]
    fn load(
        folder: &str,
        stemmer: Option<&str>,
        language: Option<&str>,
        stop_words: Option<Vec<String>>,
    ) -> PyResult<Self> {
        let path = Path::new(folder);

        let stemmer_box: Box<dyn crate::vocab::stemmer::Stemmer> = match stemmer {
            Some("snowball") => {
                let lang = language.unwrap_or("english");
                let s = SnowballStemmer::new(lang).map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!("Invalid stemmer: {}", e))
                })?;
                Box::new(s)
            }
            Some("porter") => Box::new(PorterStemmer::new()),
            Some("none") | None => Box::new(crate::vocab::stemmer::NoStemmer),
            Some(other) => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Unknown stemmer '{}', expected 'snowball', 'porter', or None",
                    other
                )));
            }
        };

        let stop_word_refs: Vec<&str> = match &stop_words {
            Some(words) => words.iter().map(|s| s.as_str()).collect(),
            None => Vec::new(),
        };

        let analyzer = if stop_word_refs.is_empty() {
            TextAnalyzer::load(path, stemmer_box)
        } else {
            TextAnalyzer::load_with_stop_words(path, stemmer_box, &stop_word_refs)
        }
        .map_err(|e| {
            pyo3::exceptions::PyIOError::new_err(format!(
                "Failed to load text analyzer from '{}': {}",
                folder, e
            ))
        })?;

        Ok(Self { inner: analyzer })
    }

    /// Load a text analyzer from a saved config (auto-configures stemmer, stop words).
    ///
    /// The index directory must contain `vocab.cbor` and `analyzer.cbor` files.
    /// All settings (stemmer, stop words, possessive filter) are restored
    /// from the saved configuration.
    #[staticmethod]
    #[pyo3(name = "from_index")]
    fn from_index(folder: &str) -> PyResult<Self> {
        let path = Path::new(folder);
        let config = TextAnalyzer::load_config(path);

        // Recreate stemmer from config
        let stemmer_box: Box<dyn crate::vocab::stemmer::Stemmer> = match config.stemmer.as_str() {
            "snowball" => {
                let s = SnowballStemmer::new(&config.language).map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!("Invalid stemmer: {}", e))
                })?;
                Box::new(s)
            }
            "porter" => Box::new(PorterStemmer::new()),
            "lucene" => {
                let language = crate::vocab::lucene::LuceneLanguage::for_language(&config.language)
                    .ok_or_else(|| {
                        pyo3::exceptions::PyValueError::new_err(format!(
                            "No Lucene analyzer for language '{}'",
                            config.language
                        ))
                    })?;
                Box::new(crate::vocab::lucene::LuceneStemmer::new(language))
            }
            _ => Box::new(crate::vocab::stemmer::NoStemmer),
        };

        // Recreate stop words from config. `stop_words_list` holds the exact
        // list a build used (Lucene, Terrier, or a custom `stop_words=[...]`
        // list alike -- it's always the resolved words, not a reference to
        // them) and takes precedence whenever non-empty. Only indices built
        // before that field existed have it empty while `stop_words` is
        // true; for those, reconstruct from `stop_words_family` (itself
        // `#[serde(default)]`, so those same old indices have it `None` too)
        // falling back to the Lucene list, which is what `stop_words` alone
        // ever meant before either field existed.
        let stop_words = if !config.stop_words_list.is_empty() {
            config.stop_words_list.clone()
        } else if config.stop_words {
            let family = config
                .stop_words_family
                .as_deref()
                .and_then(|f| crate::vocab::stopwords::StopWordFamily::from_str(f).ok())
                .unwrap_or(crate::vocab::stopwords::StopWordFamily::Lucene);
            crate::vocab::stopwords::get_stop_words_for_family(&config.language, family)
                .unwrap_or_default()
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };

        let stop_word_refs: Vec<&str> = stop_words.iter().map(|s| s.as_str()).collect();

        let mut analyzer = if stop_word_refs.is_empty() {
            TextAnalyzer::load(path, stemmer_box)
        } else {
            TextAnalyzer::load_with_stop_words(path, stemmer_box, &stop_word_refs)
        }
        .map_err(|e| {
            pyo3::exceptions::PyIOError::new_err(format!(
                "Failed to load text analyzer from '{}': {}",
                folder, e
            ))
        })?;

        // `stop_words_filter_mode` governs which of the pre-stem/post-stem
        // checks actually run (see `StopWordFilterMode`); it's independent
        // of which words ended up in `stop_word_refs` above, so it's
        // applied here explicitly rather than inferred from the loaded
        // list. `#[serde(default)]` on the field means a pre-existing
        // index without it deserializes as `Both`, so this correctly keeps
        // reproducing the old "check both" behavior for those indices.
        let filter_mode = config.stop_words_filter_mode;
        let tokenizer = config.effective_tokenizer();
        let query_stop_words = config.query_stop_words_list.clone();
        analyzer.set_config(config);
        analyzer
            .set_tokenizer(tokenizer)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        analyzer.set_stop_words_filter_mode(filter_mode);
        let query_stop_word_refs: Vec<&str> = query_stop_words.iter().map(|s| s.as_str()).collect();
        analyzer.set_query_stop_words(&query_stop_word_refs);

        Ok(Self { inner: analyzer })
    }

    /// Analyze a query string into term IDs and frequencies.
    ///
    /// Unknown terms (not in the vocabulary) are skipped.
    fn analyze_query(&self, text: &str) -> HashMap<TermIndex, f32> {
        self.inner.analyze_query(text)
    }

    /// Analyze a query string into tokens, with their offsets.
    ///
    /// Returns every token produced by the tokenizer, in text order,
    /// including stop words and terms that are not in the vocabulary.
    /// Counting the ``term_id`` that are not ``None`` gives exactly
    /// ``analyze_query(text)``.
    ///
    /// Tokens can overlap (character bigrams of ``pipeline="pyserini"`` for
    /// Chinese). See the "Query tokens and offsets" section of the guide.
    fn analyze_query_tokens(&self, text: &str) -> Vec<PyQueryToken> {
        let offsets = CodePoints::new(text);
        self.inner
            .analyze_query_tokens(text)
            .into_iter()
            .map(|token| {
                let used = matches!(token.resolved, Resolved::Term(_));
                PyQueryToken::new(token, &offsets, None, 1.0, used)
            })
            .collect()
    }

    /// Analyze a structured (matchop) query string, such as
    /// ``#combine:0=2(a #1(b c))``, into tokens and operators, with their
    /// offsets.
    ///
    /// The query is read exactly as by the search methods
    /// (``search_maxscore_query``, ...), including the errors: a malformed
    /// query raises a ``ValueError``.
    fn analyze_structured_query(&self, query: &str) -> PyResult<PyStructuredQueryAnalysis> {
        let analysis = self.inner.analyze_matchop(query).map_err(map_query_error)?;
        let offsets = CodePoints::new(query);
        let tokens = analysis
            .tokens
            .into_iter()
            .map(|t| PyQueryToken::new(t.token, &offsets, t.parent, t.weight, t.used))
            .collect();
        let operators = analysis
            .operators
            .into_iter()
            .map(|o| {
                let (name, width) = match o.operator {
                    Operator::Combine => ("combine", None),
                    Operator::Syn => ("syn", None),
                    Operator::Band => ("band", None),
                    Operator::Phrase => ("phrase", None),
                    Operator::Window(width) => ("window", Some(width)),
                };
                PyQueryOperator {
                    name,
                    width,
                    start: offsets.index(o.span.start),
                    end: offsets.index(o.span.end),
                    parent: o.parent,
                    weight: o.weight,
                    used: o.used,
                }
            })
            .collect();
        Ok(PyStructuredQueryAnalysis { tokens, operators })
    }
}

/// Converts byte offsets in a string to code point ones (Python's indices)
struct CodePoints {
    /// First byte of each character, `None` if the text is ASCII (the
    /// offsets are the same)
    starts: Option<Vec<usize>>,
}

impl CodePoints {
    fn new(text: &str) -> Self {
        Self {
            starts: (!text.is_ascii()).then(|| text.char_indices().map(|(i, _)| i).collect()),
        }
    }

    /// Number of characters before byte `offset` (a character boundary)
    fn index(&self, offset: usize) -> usize {
        match &self.starts {
            None => offset,
            Some(starts) => starts.partition_point(|&s| s < offset),
        }
    }
}

/// Python literal of an optional value
fn repr_option<T: std::fmt::Display>(value: &Option<T>) -> String {
    value.as_ref().map_or("None".to_string(), |v| v.to_string())
}

/// Python literal of a boolean
fn repr_bool(value: bool) -> &'static str {
    if value {
        "True"
    } else {
        "False"
    }
}

/// A token of a query, as read by the index's analyzer.
///
/// Returned by ``TextAnalyzer.analyze_query_tokens`` and
/// ``TextAnalyzer.analyze_structured_query``.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(name = "QueryToken", frozen, get_all, module = "impact_index")]
#[derive(Clone)]
pub struct PyQueryToken {
    /// Start of the token in the query, as a Python string index.
    start: usize,
    /// End (excluded) of the token: ``query[start:end]`` is the whole
    /// original token, including what normalization and stemming remove.
    end: usize,
    /// The term after normalization and stemming. For a stop word, the form
    /// found in the stop word list (not stemmed if it is removed before
    /// stemming); empty for a token discarded by a Lucene analyzer for its
    /// part of speech (Japanese, Korean) or its length.
    term: String,
    /// The term id, ``None`` for a stop word or if the term is not in the
    /// vocabulary.
    term_id: Option<TermIndex>,
    /// Whether the token was removed as a stop word.
    stop_word: bool,
    /// Index in ``operators`` of the operator this token is directly in;
    /// ``None`` at the top level and for plain text.
    operator: Option<usize>,
    /// Weight of the token in its parent ``#combine`` (1 elsewhere).
    weight: f32,
    /// Whether the term is searched. In plain text, all the tokens with a
    /// term id are. In a structured query, a term with an id is not
    /// searched if an operator around it is dropped, or if it is not the
    /// first known term of its word (``a-b`` only searches ``a``).
    used: bool,
}

impl PyQueryToken {
    fn new(
        token: QueryToken,
        offsets: &CodePoints,
        operator: Option<usize>,
        weight: f32,
        used: bool,
    ) -> Self {
        Self {
            start: offsets.index(token.span.start),
            end: offsets.index(token.span.end),
            term: token.term,
            term_id: match token.resolved {
                Resolved::Term(ix) => Some(ix),
                _ => None,
            },
            stop_word: token.resolved == Resolved::Stopword,
            operator,
            weight,
            used,
        }
    }
}

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[pymethods]
impl PyQueryToken {
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let term = pyo3::types::PyString::new(py, &self.term).repr()?;
        Ok(format!(
            "QueryToken(start={}, end={}, term={}, term_id={}, stop_word={}, operator={}, \
             weight={}, used={})",
            self.start,
            self.end,
            term,
            repr_option(&self.term_id),
            repr_bool(self.stop_word),
            repr_option(&self.operator),
            self.weight,
            repr_bool(self.used),
        ))
    }
}

/// An operator of a structured query.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(name = "QueryOperator", frozen, get_all, module = "impact_index")]
#[derive(Clone)]
pub struct PyQueryOperator {
    /// ``"combine"``, ``"syn"``, ``"band"``, ``"phrase"`` (``#1``) or
    /// ``"window"`` (``#uwN``).
    name: &'static str,
    /// Width of a ``"window"``, ``None`` for the others.
    width: Option<u32>,
    /// Start of the operator (its ``#``) in the query, as a Python string
    /// index.
    start: usize,
    /// End (excluded) of the operator, after its closing parenthesis.
    end: usize,
    /// Index in ``operators`` of the enclosing operator, ``None`` at the top
    /// level.
    parent: Option<usize>,
    /// Weight of the operator in its parent ``#combine`` (1 elsewhere).
    weight: f32,
    /// Whether the operator is searched: false if it, or an operator around
    /// it, is dropped (e.g. ``#1`` with a term that is not in the
    /// vocabulary).
    used: bool,
}

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[pymethods]
impl PyQueryOperator {
    fn __repr__(&self) -> String {
        format!(
            "QueryOperator(name='{}', width={}, start={}, end={}, parent={}, weight={}, used={})",
            self.name,
            repr_option(&self.width),
            self.start,
            self.end,
            repr_option(&self.parent),
            self.weight,
            repr_bool(self.used),
        )
    }
}

/// Tokens and operators of a structured query (see
/// ``TextAnalyzer.analyze_structured_query``).
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(
    name = "StructuredQueryAnalysis",
    frozen,
    get_all,
    module = "impact_index"
)]
pub struct PyStructuredQueryAnalysis {
    /// The tokens, in text order.
    tokens: Vec<PyQueryToken>,
    /// The operators, in text order: a parent comes before its children.
    operators: Vec<PyQueryOperator>,
}

/// Python module for sparse index construction, compression, and search.
#[pymodule]
fn impact_index(_py: Python, module: &Bound<'_, PyModule>) -> PyResult<()> {
    // Init logging
    pyo3_log::init();
    debug!("Loading xpmir-rust extension");

    module.add_class::<PyBuilderOptions>()?;
    module.add_class::<PyIndexView>()?;
    module.add_class::<PyTermImpact>()?;
    module.add_class::<PyScoredDocument>()?;
    module.add_class::<PyDocIdCompressor>()?;
    module.add_class::<PyImpactCompressorFactory>()?;
    module.add_class::<PyTransform>()?;
    module.add_class::<PyIndexBuilder>()?;
    module.add_class::<PySparseIndex>()?;
    module.add_class::<PySparseIndexIterator>()?;

    module.add_class::<PyEliasFanoCompressor>()?;
    module.add_class::<PyBitPackingCompressor>()?;
    module.add_class::<PyPForCompressor>()?;
    module.add_class::<PyImpactQuantizer>()?;
    module.add_class::<PyGlobalQuantizerFactory>()?;
    module.add_class::<PyBitPackedIntCompressor>()?;
    module.add_class::<PyQuantizedBitPackedCompressor>()?;
    module.add_class::<PyCompressionTransform>()?;
    module.add_class::<PySplitIndexTransform>()?;
    module.add_class::<PyReorderTransform>()?;
    module.add_class::<PyBmpSearcher>()?;
    #[cfg(feature = "seismic")]
    module.add_class::<PySeismicSearcher>()?;

    module.add_class::<PyDocument>()?;
    module.add_class::<PyDocumentStoreBuilder>()?;
    module.add_class::<PyDocumentStore>()?;

    // BM25 / Scoring
    module.add_class::<PyDocMetadata>()?;
    module.add_class::<PyBM25Scoring>()?;
    module.add_class::<PyScoredIndex>()?;
    module.add_class::<PyQuantizerParams>()?;
    module.add_class::<PySegmentedIndex>()?;
    module.add_class::<PySegmentScoredDocument>()?;
    module.add_class::<PyBOWIndexBuilder>()?;
    module.add_class::<PyTextAnalyzer>()?;
    module.add_class::<PyQueryToken>()?;
    module.add_class::<PyQueryOperator>()?;
    module.add_class::<PyStructuredQueryAnalysis>()?;

    // Functions
    /// Sets how index files are copied (e.g. by ``compress``, ``reorder`` or
    /// index migrations), for the whole process.
    ///
    /// Args:
    ///     mode: ``"auto"`` (default: copies through a user-space buffer when
    ///         the source or destination is on a network filesystem such as
    ///         NFS, Linux only; native copy otherwise), ``"buffered"``
    ///         (always a user-space copy) or ``"native"`` (always the OS
    ///         copy, i.e. ``copy_file_range`` on Linux).
    ///
    /// The native copy on NFS v4.2 asks the server to copy, which some
    /// servers never complete (the process hangs in ``nfs42_proc_copy``).
    /// Without a call, the mode comes from ``$IMPACT_INDEX_COPY_MODE``.
    #[pyfn(module)]
    #[pyo3(name = "set_copy_mode")]
    fn py_set_copy_mode(mode: &str) -> PyResult<()> {
        let mode = mode
            .parse::<crate::CopyMode>()
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        crate::set_copy_mode(mode);
        Ok(())
    }

    /// Returns the current file copy mode (``"auto"``, ``"buffered"`` or
    /// ``"native"``), see :func:`set_copy_mode`.
    #[pyfn(module)]
    #[pyo3(name = "copy_mode")]
    fn py_copy_mode() -> &'static str {
        crate::copy_mode().name()
    }

    /// Get the built-in stop word list for a language and family.
    ///
    /// Args:
    ///     language: Language name (e.g. "english", "french").
    ///     family: ``"lucene"`` (default, unchanged from before this
    ///         parameter existed) or ``"terrier"``. Terrier only has an
    ///         English list; other languages are Lucene-only.
    #[pyfn(module)]
    #[pyo3(name = "get_stop_words")]
    #[pyo3(signature = (language, family=None))]
    fn py_get_stop_words(language: &str, family: Option<&str>) -> PyResult<Vec<String>> {
        let family = match family {
            None => crate::vocab::stopwords::StopWordFamily::Lucene,
            Some(f) => crate::vocab::stopwords::StopWordFamily::from_str(f)
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
        };
        crate::vocab::stopwords::get_stop_words_for_family(language, family)
            .map(|words| words.into_iter().map(|s| s.to_string()).collect())
            .ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "No {} stop words for language '{}'",
                    family, language
                ))
            })
    }

    /// Downloads (if not already there) a dictionary, and returns its path:
    /// ``"icu"`` (the ICU4X data used by the ``"icu"`` tokenizer and the
    /// Lucene Thai analyzer), or a morphological dictionary used by the
    /// Japanese (``"ipadic"``) and Korean (``"ko-dic"``) Lucene analyzers.
    /// Dictionaries are stored in ``$IMPACT_INDEX_CACHE`` or the OS cache
    /// directory (``~/.cache/impact-index`` on Linux).
    #[pyfn(module)]
    #[pyo3(name = "download_dictionary")]
    fn py_download_dictionary(name: &str) -> PyResult<String> {
        let path = match parse_dictionary(name)? {
            Dictionary::Icu => crate::vocab::icu::download_data(),
            Dictionary::Morph(dict) => crate::vocab::lucene::morph::download_dictionary(dict),
        };
        path.map(|p| p.to_string_lossy().to_string())
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))
    }

    /// Downloads the resources needed to analyze text in ``language`` with
    /// ``pipeline`` (so that indexing can then run without network access,
    /// e.g. on cluster nodes sharing the cache directory), and returns their
    /// paths. Resources are dictionaries: the ICU4X data for languages
    /// written without spaces (Chinese, Japanese, Thai, Lao, Khmer, Burmese)
    /// without pipeline, or for Thai with ``pipeline="pyserini"``; the
    /// morphological dictionaries of the Japanese and Korean Lucene
    /// analyzers (``pipeline="pyserini"``).
    #[pyfn(module)]
    #[pyo3(name = "prepare_analyzer")]
    #[pyo3(signature = (language, pipeline=None))]
    fn py_prepare_analyzer(language: &str, pipeline: Option<&str>) -> PyResult<Vec<String>> {
        use crate::vocab::analyzer::Tokenizer;
        use crate::vocab::lucene::LuceneLanguage;
        let io_err = |e: std::io::Error| pyo3::exceptions::PyIOError::new_err(e.to_string());
        let path = |p: PathBuf| p.to_string_lossy().to_string();
        if !pipeline.is_some_and(|p| p.eq_ignore_ascii_case("pyserini")) {
            return if Tokenizer::default_for_language(language) == Tokenizer::Icu {
                Ok(vec![path(
                    crate::vocab::icu::download_data().map_err(io_err)?,
                )])
            } else {
                Ok(Vec::new())
            };
        }
        let Some(lucene) =
            LuceneLanguage::resolve(language).map_err(pyo3::exceptions::PyValueError::new_err)?
        else {
            return Ok(Vec::new());
        };
        let mut paths = Vec::new();
        if lucene == LuceneLanguage::Thai {
            paths.push(path(crate::vocab::icu::download_data().map_err(io_err)?));
        }
        if let Some(dict) = lucene.dictionary() {
            paths.push(path(
                crate::vocab::lucene::morph::download_dictionary(dict).map_err(io_err)?,
            ));
        }
        Ok(paths)
    }

    /// Sets the path of a dictionary instead of the cache: the ICU4X data
    /// file (``"icu"``, to be called before any ICU tokenization), or the
    /// directory of a morphological dictionary (``"ipadic"`` or
    /// ``"ko-dic"``), overriding the one recorded in indices (e.g. for an
    /// index built on another machine).
    #[pyfn(module)]
    #[pyo3(name = "set_dictionary_path")]
    fn py_set_dictionary_path(name: &str, path: &str) -> PyResult<()> {
        match parse_dictionary(name)? {
            Dictionary::Icu => crate::vocab::icu::set_data_path(PathBuf::from(path)),
            Dictionary::Morph(dict) => {
                crate::vocab::lucene::morph::set_dictionary_path(dict, PathBuf::from(path))
            }
        }
        Ok(())
    }

    Ok(())
}

/// Dictionaries that can be downloaded / located from Python
enum Dictionary {
    /// ICU4X segmentation data (see [`crate::vocab::icu`])
    Icu,
    Morph(crate::vocab::lucene::morph::MorphDictionary),
}

fn parse_dictionary(name: &str) -> PyResult<Dictionary> {
    if name.eq_ignore_ascii_case("icu") {
        return Ok(Dictionary::Icu);
    }
    crate::vocab::lucene::morph::MorphDictionary::from_name(name)
        .map(Dictionary::Morph)
        .ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "Unknown dictionary '{}', expected 'icu', 'ipadic' or 'ko-dic'",
                name
            ))
        })
}

#[cfg(feature = "stub-gen")]
pyo3_stub_gen::define_stub_info_gatherer!(stub_info);
