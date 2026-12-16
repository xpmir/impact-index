"""Origin of query terms: token offsets in plain text and structured queries."""

import os
import random
from collections import Counter

import pytest

import impact_index

# Made-up documents (no real data)
DOCS = [
    "how to boil an egg and the time it takes to boil",
    "eggs boiling for 3.5 minutes, 1,000 times",
    "the u.s.a recipe: running water",
    "水煮蛋 recipe",
    "a city guide for the budget traveller",
]


def build(tmp_path, texts=DOCS, **kwargs):
    kwargs = {"stemmer": "porter", "stop_words": True, **kwargs}
    builder = impact_index.BOWIndexBuilder(str(tmp_path / "bow"), **kwargs)
    builder.add_texts(list(enumerate(texts)))
    return builder.build(True)


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    return build(tmp_path_factory.mktemp("offsets"), positions=True)


@pytest.fixture(scope="module")
def analyzer(index):
    return index.analyzer()


def kind(token):
    """One of the three cases"""
    if token.stop_word:
        assert token.term_id is None
        return "stop"
    return "unknown" if token.term_id is None else "term"


def describe(text, tokens):
    return [(text[t.start : t.end], t.term, kind(t)) for t in tokens]


def check_plain(analyzer, text):
    """Invariants of plain text; returns the tokens"""
    tokens = analyzer.analyze_query_tokens(text)
    counts = Counter(t.term_id for t in tokens if t.term_id is not None)
    assert counts == analyzer.analyze_query(text)
    assert [t.start for t in tokens] == sorted(t.start for t in tokens)
    for t in tokens:
        assert 0 <= t.start < t.end <= len(text)
        assert t.operator is None and t.weight == 1
        assert t.used == (t.term_id is not None)
    return tokens


@pytest.mark.parametrize(
    "text,expected",
    [
        ("boil-egg-time", ["boil", "egg", "time"]),
        ("boil/egg/time", ["boil", "egg", "time"]),
        ("boil+egg", ["boil", "egg"]),
        ("3.5", ["3.5"]),
        ("1,000", ["1,000"]),
        ("u.s.a", ["u.s.a"]),
        ("水煮蛋", ["水", "煮", "蛋"]),
    ],
)
def test_known_terms(analyzer, text, expected):
    tokens = check_plain(analyzer, text)
    assert describe(text, tokens) == [(t, t, "term") for t in expected]


@pytest.mark.parametrize("sep", [".", ":", "·", "_", "'"])
def test_unsplit_words_are_one_unknown_token(analyzer, sep):
    text = sep.join(["boil", "egg", "time"])
    (token,) = check_plain(analyzer, text)
    assert (token.start, token.end, kind(token)) == (0, len(text), "unknown")


def test_stop_words_unknown_words_and_repeats(analyzer):
    text = "the egg zork egg It's"
    assert describe(text, check_plain(analyzer, text)) == [
        ("the", "the", "stop"),
        ("egg", "egg", "term"),
        ("zork", "zork", "unknown"),
        ("egg", "egg", "term"),
        # Possessive filter: the offsets are those of the original token
        ("It's", "it", "stop"),
    ]


def test_stemming_keeps_the_original_word(analyzer):
    text = "Boiling EGGS"
    tokens = check_plain(analyzer, text)
    assert describe(text, tokens) == [
        ("Boiling", "boil", "term"),
        ("EGGS", "egg", "term"),
    ]


def test_offsets_are_code_points(analyzer):
    # 2, 3 and 4 bytes characters, and "İ" whose lowercase is longer
    text = "é 蛋 🥚 İİ é egg"
    tokens = check_plain(analyzer, text)
    assert text[tokens[-1].start : tokens[-1].end] == "egg"
    assert tokens[-1].start == text.index("egg")
    assert [text[t.start : t.end] for t in tokens] == [
        "é",
        "蛋",
        "İİ",
        "é",
        "egg",
    ]


@pytest.mark.parametrize("text", ["", "  \n", "... - 🥚"])
def test_no_token(analyzer, text):
    assert check_plain(analyzer, text) == []
    analysis = analyzer.analyze_structured_query(text)
    assert analysis.tokens == [] and analysis.operators == []


def test_repr(analyzer):
    assert repr(analyzer.analyze_query_tokens("o'x")[0]) == (
        'QueryToken(start=0, end=3, term="o\'x", term_id=None, stop_word=False, '
        "operator=None, weight=1, used=False)"
    )


needs_dictionaries = pytest.mark.skipif(
    not os.environ.get("IMPACT_INDEX_TEST_DICTIONARIES"),
    reason="set IMPACT_INDEX_TEST_DICTIONARIES=1 to test (downloads dictionaries)",
)

# Texts mixing scripts, widths and separators, for each analyzer
PIECES = (
    "boil eggs the it's king’s don't U.S.A. e.g. 3.14 1,000 İstanbul STRASSE straße "
    "ΣΑΣ ﬁne Ａｂｃ ｶﾞｷﾞ ﾊﾟﾝ パン 水煮蛋 北京是中国的首都 東京は日本の首都です 食べました "
    "서울은 한국의 수도입니다 갔다 했어요 大韓民國 กรุงเทพเป็นเมืองหลวง ๑๒๓ می‌روم المدارس "
    "स्कूल हूँ ০১২ నేను l'école qu’il 🥚 é 𠀋𠀋 _x_ ..."
).split()


@pytest.mark.parametrize(
    "options",
    [
        {"stemmer": "snowball", "tokenizer": "standard"},
        {"stemmer": "porter", "tokenizer": "lucene-english"},
        {"stemmer": "porter", "tokenizer": "pisa-english", "stop_words": ["boils"]},
        {"stemmer": "porter", "tokenizer": "icu"},
        {"pipeline": "terrier-pisa"},
        *(
            {"pipeline": "pyserini", "language": language}
            for language in "en ar bn de es fa fi fr hi id ru sw te th zh".split()
        ),
        *(
            pytest.param(
                {"pipeline": "pyserini", "language": language}, marks=needs_dictionaries
            )
            for language in ("ja", "ko")
        ),
    ],
    ids=lambda o: "-".join(map(str, o.values())),
)
def test_all_analyzers(tmp_path, options):
    if "pipeline" not in options:
        options = {"stop_words": True, **options}
    rng = random.Random(0)
    texts = [
        "".join(p + rng.choice(["", " ", "-", "\n"]) for p in rng.sample(PIECES, 12))
        for _ in range(40)
    ]
    builder = impact_index.BOWIndexBuilder(str(tmp_path / "bow"), **options)
    builder.add_texts(list(enumerate(texts[:20])))
    analyzer = builder.build(True).analyzer()

    kinds = Counter()
    for text in texts:
        tokens = check_plain(analyzer, text)
        kinds.update(map(kind, tokens))
        for t in tokens:
            assert not text[t.start].isspace() and not text[t.end - 1].isspace()
    assert kinds["term"] and kinds["unknown"]


def test_overlapping_bigrams(tmp_path):
    builder = impact_index.BOWIndexBuilder(
        str(tmp_path), pipeline="pyserini", language="zh"
    )
    # Halfwidth "ga" is two characters (letter and voice mark), but one after
    # normalization
    text = "é 水煮蛋 ｶﾞｷ"
    builder.add_text(0, text)
    tokens = check_plain(builder.build(True).analyzer(), text)
    assert describe(text, tokens) == [
        ("é", "é", "term"),
        ("水煮", "水煮", "term"),
        ("煮蛋", "煮蛋", "term"),
        ("ｶﾞｷ", "ガキ", "term"),
    ]
    assert [(t.start, t.end) for t in tokens] == [(0, 1), (2, 4), (3, 5), (6, 9)]


@needs_dictionaries
@pytest.mark.parametrize(
    "language,text,expected",
    [
        (
            "ja",
            " 東京は\n食べました",
            # Base form; particles and auxiliaries are removed by their tag
            [
                ("東京", "東京"),
                ("は", ""),
                ("食べ", "食べる"),
                ("まし", ""),
                ("た", ""),
            ],
        ),
        (
            "ko",
            " 大韓民國 수도입니다",
            [
                # Reading of the hanja
                ("大韓", "대한"),
                ("民國", "민국"),
                ("수도", "수도"),
                # Contraction: its morphemes have the offsets of the word
                ("입니다", "이"),
                ("입니다", ""),
            ],
        ),
    ],
)
def test_morphological_analyzers(tmp_path, language, text, expected):
    builder = impact_index.BOWIndexBuilder(
        str(tmp_path), pipeline="pyserini", language=language
    )
    builder.add_text(0, text)
    tokens = check_plain(builder.build(True).analyzer(), text)
    assert describe(text, tokens) == [
        (word, term, "term" if term else "stop") for word, term in expected
    ]


# ---------------------------------------------------------------------
# Structured queries
# ---------------------------------------------------------------------


def operators(query, analysis):
    return [
        (query[o.start : o.end], o.name, o.parent, o.weight, o.used)
        for o in analysis.operators
    ]


def leaves(query, analysis):
    return [
        (query[t.start : t.end], kind(t), t.operator, t.weight, t.used)
        for t in analysis.tokens
    ]


def test_structured_nested(analyzer):
    query = (
        "é #combine:0=2:2=0.5(eggs #1(boiling the water) #combine:1=3(zork time)) egg"
    )
    analysis = analyzer.analyze_structured_query(query)
    assert operators(query, analysis) == [
        (query[2:-4], "combine", None, 1, True),
        ("#1(boiling the water)", "phrase", 0, 1, True),
        ("#combine:1=3(zork time)", "combine", 0, 0.5, True),
    ]
    assert leaves(query, analysis) == [
        ("é", "unknown", None, 1, False),
        ("eggs", "term", 0, 2, True),
        ("boiling", "term", 1, 1, True),
        ("the", "stop", 1, 1, False),
        ("water", "term", 1, 1, True),
        ("zork", "unknown", 2, 1, False),
        ("time", "term", 2, 3, True),
        ("egg", "term", None, 1, True),
    ]
    ids = {t.term: t.term_id for t in analysis.tokens}
    assert analyzer.analyze_query("boiled") == {ids["boil"]: 1}


def test_structured_dropped_operators(analyzer):
    query = "egg #band(#syn(boil zork) #uw8 ( water zork )) #syn(zork)"
    analysis = analyzer.analyze_structured_query(query)
    assert operators(query, analysis) == [
        ("#band(#syn(boil zork) #uw8 ( water zork ))", "band", None, 1, False),
        ("#syn(boil zork)", "syn", 0, 1, False),
        ("#uw8 ( water zork )", "window", 0, 1, False),
        ("#syn(zork)", "syn", None, 1, False),
    ]
    assert [o.width for o in analysis.operators] == [None, None, 8, None]
    # Known terms, but not searched
    assert leaves(query, analysis) == [
        ("egg", "term", None, 1, True),
        ("boil", "term", 1, 1, False),
        ("zork", "unknown", 1, 1, False),
        ("water", "term", 2, 1, False),
        ("zork", "unknown", 2, 1, False),
        ("zork", "unknown", 3, 1, False),
    ]


def test_structured_word_with_several_tokens(analyzer):
    """Only the first known term of a word is searched"""
    query = "#combine:0=2(the-zork-boil-egg time)"
    analysis = analyzer.analyze_structured_query(query)
    assert leaves(query, analysis) == [
        ("the", "stop", 0, 2, False),
        ("zork", "unknown", 0, 2, False),
        ("boil", "term", 0, 2, True),
        ("egg", "term", 0, 2, False),
        ("time", "term", 0, 1, True),
    ]


@pytest.mark.parametrize(
    "query", ["#combine(a", "a)", "#nope(a)", "#combine:x(a)", "#1(#syn(a))", "#uw1(a)"]
)
def test_structured_errors_are_those_of_the_search(index, analyzer, query):
    with pytest.raises(ValueError) as expected:
        index.search_maxscore_query(query, 10)
    with pytest.raises(ValueError) as error:
        analyzer.analyze_structured_query(query)
    assert str(error.value) == str(expected.value)


def rebuild(analysis):
    """The query as nested dicts, from the parts marked as used"""
    nodes = []
    children = {None: []}
    for i, o in enumerate(analysis.operators):
        children[i] = []
        nodes.append((o.start, o.parent, o.weight, o.used, i))
    for t in analysis.tokens:
        nodes.append((t.start, t.operator, t.weight, t.used, t))
    for _, parent, weight, used, node in sorted(nodes, key=lambda n: n[0]):
        if used:
            children[parent].append((weight, node))

    def to_dict(node):
        if not isinstance(node, int):
            return {"term": node.term_id}
        o, inside = analysis.operators[node], children[node]
        if o.name == "combine":
            return {"combine": [[w, to_dict(c)] for w, c in inside]}
        if o.name == "band":
            return {"band": [to_dict(c) for _, c in inside]}
        terms = [t.term_id for _, t in inside]
        if o.name == "window":
            return {"window": {"terms": terms, "width": o.width}}
        return {o.name: terms}

    return {"combine": [[w, to_dict(c)] for w, c in children[None]]}


def test_structured_analysis_gives_the_searched_query(index, analyzer):
    """Searching what the analysis says is used is searching the string"""
    rng = random.Random(1)
    words = (
        "egg eggs boil boil-egg the zork water time recipe 3.5 水煮蛋 it's city".split()
    )

    def node(depth, inside_band=False):
        op = rng.choice(["word"] * 3 + ["combine", "syn", "band", "#1", "#uw8"])
        if depth == 0 or op == "word" or (inside_band and op == "combine"):
            return rng.choice(words)
        if op in ("combine", "band"):
            n = rng.randint(1, 4)
            inside = [node(depth - 1, inside_band or op == "band") for _ in range(n)]
            weights = "".join(f":{i}={rng.choice([0.5, 2, 3])}" for i in range(0, n, 2))
            return f"#{op}{weights if op == 'combine' else ''}({' '.join(inside)})"
        inside = rng.choices(words, k=rng.randint(1, 3))
        return f"{op if op[0] == '#' else '#' + op}({' '.join(inside)})"

    scored = index.with_scoring(impact_index.BM25Scoring())
    non_empty = 0
    for _ in range(300):
        query = " ".join(node(3) for _ in range(rng.randint(1, 3)))
        analysis = analyzer.analyze_structured_query(query)
        expected = scored.search_maxscore_query(query, 10)
        rebuilt = rebuild(analysis)
        if not rebuilt["combine"]:
            assert expected == []
            continue
        got = scored.search_maxscore_query(rebuilt, 10)
        assert [(r.docid, r.score) for r in got] == [
            (r.docid, r.score) for r in expected
        ], query
        non_empty += bool(expected)
    assert non_empty > 100
