import random

import pandas as pd

from vfm.keywords import extract_keywords, format_keyword_table, keywords_by_label, word_frequencies
from vfm.preprocess import ChineseTokenizer
from vfm.topics import (
    combine_topic_keywords,
    fit_lda,
    keyword_overlap,
    save_pyldavis,
    select_k,
    topics_to_frame,
)

THEMES = [
    ["画面", "唯美", "画风", "国风", "精致", "壁纸"],
    ["配乐", "音乐", "好听", "周深", "歌曲", "配音"],
    ["剧情", "女主", "自私", "三观", "编剧", "台词"],
]


def _theme_docs(n_per_theme: int = 24, seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    docs = []
    for _ in range(n_per_theme):
        for theme in THEMES:
            words = theme[:]
            rng.shuffle(words)
            docs.append(" ".join(words * 2))
    return docs


def test_extract_keywords_tfidf_and_table():
    texts = ["画面太美了国风画风很精致", "配乐太好听了周深的声音", "画面唯美配乐好听"]
    kw = extract_keywords(texts, ChineseTokenizer(user_dict=["周深"]), topn=8)
    assert list(kw.columns) == ["rank", "word", "weight"]
    assert kw["rank"].tolist() == list(range(1, len(kw) + 1))
    assert {"画面", "配乐"} & set(kw["word"])

    df = pd.DataFrame({"clean_text": texts, "sentiment_label": [2, 2, 0]})
    by_label = keywords_by_label(df, ChineseTokenizer(user_dict=["周深"]), topn=5)
    assert set(by_label) == {2, 0}
    table = format_keyword_table(by_label, per_label=4)
    assert list(table.columns)[0] == "情感"
    assert table["情感"].tolist() == ["积极", "消极"]
    assert table.shape == (2, 5)

    freq = word_frequencies(["画面太美了画面", "画面配乐"], ChineseTokenizer(), topn=5)
    assert freq["画面"] == 3


def test_extract_keywords_textrank():
    texts = ["画面太美国风画风很精致", "画面唯美配乐好听", "配乐好听周深的声音"] * 3
    kw = extract_keywords(texts, ChineseTokenizer(user_dict=["周深"]), topn=6, method="textrank")
    assert "word" in kw.columns and len(kw) > 0


def test_fit_lda_finds_three_themes():
    docs = _theme_docs(24)
    res = fit_lda(docs, k=3, n_top_words=10, max_iter=20, random_state=42, compute_coherence=False)
    assert res.k == 3 and len(res.topics) == 3
    assert res.doc_topic.shape == (len(docs), 3)
    assert abs(float(res.doc_topic.sum(axis=1).mean()) - 1.0) < 1e-6
    assert res.doc_topic.shape[0] == len(res.doc_lengths) == res.n_docs
    # 每个主题的 top 词应基本落在单一主题词集合里
    for topic in res.topics:
        top = {w for w, _ in topic[:4]}
        assert any(len(top & set(theme)) >= 3 for theme in THEMES), top
    frame = topics_to_frame(res)
    assert len(frame) == 3 and "关键词" in frame.columns
    combo = combine_topic_keywords(res, per_topic=3)
    assert len(combo) > 0


def test_select_k_and_pyldavis_export(tmp_path):
    docs = _theme_docs(16, seed=2)
    table, best_k = select_k(docs, k_candidates=(2, 3), n_top_words=10, max_iter=15)
    assert set(table["k"]) == {2, 3}
    assert "perplexity" in table.columns and "coherence" in table.columns
    assert best_k in (2, 3)

    res = fit_lda(docs, k=3, n_top_words=10, max_iter=15, compute_coherence=False)
    out = save_pyldavis(res, tmp_path / "ldavis.html", title="test")
    html = open(out, encoding="utf-8").read()
    assert "ldavis" in html.lower() or "d3" in html.lower()
    assert len(html) > 3000


def test_keyword_overlap():
    a = ["画面", "音乐", "剧情", "女主"]
    b = ["画面", "音乐", "编剧", "三观"]
    ov = keyword_overlap(a, b, topn=4)
    assert ov["overlap_ratio"] == 0.5
    assert abs(ov["jaccard"] - 2 / 6) < 1e-3
    assert keyword_overlap([], b)["overlap_ratio"] == 0.0
