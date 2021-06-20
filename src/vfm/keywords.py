"""关键词提取：按情感分组（表 2/3）与词云词频。"""
from __future__ import annotations

from collections import Counter
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from vfm.preprocess import ChineseTokenizer, LABEL_NAMES, make_tokenizer


def _to_token_docs(texts: Iterable[str], tokenizer: ChineseTokenizer | None) -> list[str]:
    tok = tokenizer or ChineseTokenizer()
    docs = []
    for t in texts:
        s = "" if t is None else str(t)
        docs.append(" ".join(tok.cut(s)))
    return docs


def extract_keywords(
    texts: Iterable[str],
    tokenizer: ChineseTokenizer | None = None,
    topn: int = 20,
    method: str = "tfidf",
) -> pd.DataFrame:
    """从一组文本中提取 topn 关键词，返回列 [rank, word, weight]。"""
    texts = ["" if t is None else str(t) for t in texts]
    if method == "textrank":
        import jieba.analyse

        tok = tokenizer or ChineseTokenizer()
        for w in getattr(tok, "user_words", []):
            jieba.add_word(w)
        weights: dict[str, float] = Counter()
        for t in texts:
            for word, w in jieba.analyse.textrank(t, topK=topn * 2, withWeight=True, allowPOS=("ns", "n", "vn", "v", "nr", "a", "an", "i")):
                weights[word] += float(w)
        ranked = sorted(weights.items(), key=lambda kv: -kv[1])[:topn]
        return pd.DataFrame(ranked, columns=["word", "weight"]).assign(rank=lambda d: range(1, len(d) + 1))[["rank", "word", "weight"]]

    docs = _to_token_docs(texts, tokenizer)
    docs = [d for d in docs if d.strip()]
    if not docs:
        return pd.DataFrame(columns=["rank", "word", "weight"])
    vec = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, sublinear_tf=True)
    try:
        X = vec.fit_transform(docs)
    except ValueError:
        return pd.DataFrame(columns=["rank", "word", "weight"])
    scores = np.asarray(X.mean(axis=0)).ravel()
    vocab = vec.get_feature_names_out()
    order = np.argsort(-scores)[:topn]
    rows = [{"rank": i + 1, "word": str(vocab[j]), "weight": round(float(scores[j]), 6)} for i, j in enumerate(order)]
    return pd.DataFrame(rows)


def keywords_by_label(
    df: pd.DataFrame,
    tokenizer: ChineseTokenizer | None = None,
    label_col: str = "sentiment_label",
    text_col: str | None = None,
    labels: tuple[int, ...] = (2, 0),
    topn: int = 20,
    method: str = "tfidf",
) -> dict[int, pd.DataFrame]:
    """按情感标签分组提取关键词；空组返回空表。"""
    if text_col is None:
        text_col = "clean_text" if "clean_text" in df.columns else "text"
    out: dict[int, pd.DataFrame] = {}
    for lab in labels:
        sub = df[df[label_col] == lab]
        out[lab] = extract_keywords(sub[text_col].fillna("").astype(str).tolist(), tokenizer, topn=topn, method=method)
    return out


def format_keyword_table(
    kw_by_label: dict[int, pd.DataFrame],
    per_label: int = 10,
    label_names: dict[int, str] | None = None,
) -> pd.DataFrame:
    """整理成表 2/3 的形式：一行一个情感类别，列为关键词 1..N。"""
    names = label_names or LABEL_NAMES
    rows = []
    for lab in (2, 0):
        if lab not in kw_by_label:
            continue
        words = kw_by_label[lab]["word"].head(per_label).tolist()
        row = {"情感": names.get(lab, str(lab))}
        for i in range(per_label):
            row[f"关键词{i + 1}"] = words[i] if i < len(words) else ""
        rows.append(row)
    return pd.DataFrame(rows)


def word_frequencies(
    texts: Iterable[str],
    tokenizer: ChineseTokenizer | None = None,
    topn: int = 120,
) -> dict[str, float]:
    """词频统计（用于词云）。"""
    tok = tokenizer or make_tokenizer({})
    counter: Counter[str] = Counter()
    for t in texts:
        counter.update(tok.cut("" if t is None else str(t)))
    return dict(counter.most_common(topn))


def count_keywords(texts: Iterable[str], tokenizer: ChineseTokenizer | None = None, topn: int = 12) -> list[tuple[str, float]]:
    """TF-IDF 关键词列表 [(word, weight)]，用于爆发窗口。"""
    df = extract_keywords(texts, tokenizer, topn=topn, method="tfidf")
    return [(r.word, float(r.weight)) for r in df.itertuples(index=False)]
