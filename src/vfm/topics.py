"""LDA 主题挖掘：CountVectorizer + LatentDirichletAllocation、K 选择（困惑度/一致性）、pyLDAvis、跨平台重合率。"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

logger = logging.getLogger(__name__)


@dataclass
class LdaResult:
    k: int
    vectorizer: CountVectorizer
    lda: LatentDirichletAllocation
    doc_topic: np.ndarray            # [n_docs, k] 归一化
    doc_lengths: np.ndarray          # [n_docs]
    term_freq: np.ndarray            # [n_terms]
    vocab: np.ndarray                # [n_terms]
    topics: list[list[tuple[str, float]]] = field(default_factory=list)
    perplexity: float = float("nan")
    coherence: float | None = None
    n_docs: int = 0
    message: str = ""

    def top_words(self, topic_idx: int, n: int | None = None) -> list[str]:
        words = [w for w, _ in self.topics[topic_idx]]
        return words[:n] if n else words

    def to_markdown(self, n: int = 12) -> str:
        lines = []
        for i, topic in enumerate(self.topics):
            words = "、".join(w for w, _ in topic[:n])
            lines.append(f"- 主题{i + 1}：{words}")
        return "\n".join(lines)


def _make_vectorizer(max_df: float, min_df, max_features: int | None = None) -> CountVectorizer:
    return CountVectorizer(
        tokenizer=str.split,
        preprocessor=None,
        token_pattern=None,
        lowercase=False,
        max_df=max_df,
        min_df=min_df,
        max_features=max_features,
    )


def _fit_vectorizer(token_docs: list[str], max_df: float, min_df):
    """尝试按配置参数拟合词袋；语料过小时放宽 min_df 避免空词表。"""
    attempts = [(max_df, min_df)]
    if isinstance(min_df, float) and float(min_df) < 1:
        attempts += [(max_df, 1), (max_df, 2), (1.0, 2), (1.0, 1)]
    else:
        attempts += [(max_df, 2), (1.0, 1)]
    last_err: Exception | None = None
    for mdf, mindf in attempts:
        try:
            vec = _make_vectorizer(mdf, mindf)
            X = vec.fit_transform(token_docs)
            if X.shape[1] > 0 and X.shape[0] > 0:
                return vec, X
        except ValueError as exc:
            last_err = exc
    raise ValueError(f"无法构建词袋（语料过小或全是停用词）: {last_err}")


def _coherence(topics_words: list[list[str]], tokenized_docs: list[list[str]]) -> float | None:
    try:
        from gensim.corpora import Dictionary
        from gensim.models import CoherenceModel

        dictionary = Dictionary(tokenized_docs)
        cm = CoherenceModel(topics=topics_words, texts=tokenized_docs, dictionary=dictionary, coherence="c_v", processes=1)
        val = float(cm.get_coherence())
        return round(val, 6) if val == val else None
    except Exception as exc:  # pragma: no cover
        logger.warning("coherence 计算失败: %s", exc)
        return None


def fit_lda(
    token_docs: list[str] | pd.Series,
    k: int = 3,
    max_df: float = 0.99,
    min_df: float | int = 0.002,
    n_top_words: int = 30,
    max_iter: int = 30,
    learning_method: str = "batch",
    random_state: int = 42,
    compute_coherence: bool = True,
) -> LdaResult:
    """在已分词文本（空格分隔字符串）上训练 LDA。"""
    docs = [str(d) for d in list(token_docs)]
    if len(docs) == 0:
        raise ValueError("文档为空，无法训练 LDA")
    vectorizer, X = _fit_vectorizer(docs, max_df, min_df)
    lda = LatentDirichletAllocation(
        n_components=int(k),
        max_iter=int(max_iter),
        learning_method=learning_method,
        random_state=int(random_state),
    )
    lda.fit(X)
    vocab = vectorizer.get_feature_names_out()
    topic_term = np.asarray(lda.components_, dtype=np.float64)
    topic_term = topic_term / np.clip(topic_term.sum(axis=1, keepdims=True), 1e-12, None)

    topics: list[list[tuple[str, float]]] = []
    for row in topic_term:
        order = np.argsort(-row)[: int(n_top_words)]
        topics.append([(str(vocab[j]), round(float(row[j]), 6)) for j in order])

    doc_topic_raw = np.asarray(lda.transform(X), dtype=np.float64)
    doc_topic = doc_topic_raw / np.clip(doc_topic_raw.sum(axis=1, keepdims=True), 1e-12, None)
    doc_lengths = np.asarray(X.sum(axis=1)).ravel().astype(np.float64)
    term_freq = np.asarray(X.sum(axis=0)).ravel().astype(np.float64)

    coh = None
    if compute_coherence:
        tokenized = [d.split() for d in docs]
        coh = _coherence([[w for w, _ in t] for t in topics], tokenized)

    return LdaResult(
        k=int(k),
        vectorizer=vectorizer,
        lda=lda,
        doc_topic=doc_topic,
        doc_lengths=doc_lengths,
        term_freq=term_freq,
        vocab=np.asarray(vocab),
        topics=topics,
        perplexity=float(lda.perplexity(X)),
        coherence=coh,
        n_docs=len(docs),
    )


def select_k(
    token_docs: list[str] | pd.Series,
    k_candidates: list[int] | tuple[int, ...] = (2, 3, 4, 5),
    max_df: float = 0.99,
    min_df: float | int = 0.002,
    n_top_words: int = 20,
    max_iter: int = 30,
    random_state: int = 42,
) -> tuple[pd.DataFrame, int]:
    """遍历 K 计算困惑度与 c_v 一致性，返回 (评估表, 推荐 K)。"""
    rows = []
    docs = [str(d) for d in list(token_docs)]
    for k in k_candidates:
        if k <= 1 or k >= max(2, len(docs)):
            continue
        try:
            res = fit_lda(
                docs, k=k, max_df=max_df, min_df=min_df, n_top_words=n_top_words,
                max_iter=max_iter, random_state=random_state, compute_coherence=True,
            )
            rows.append({"k": k, "perplexity": round(res.perplexity, 2), "coherence": res.coherence, "n_docs": res.n_docs})
        except Exception as exc:
            rows.append({"k": k, "perplexity": np.nan, "coherence": None, "n_docs": len(docs), "error": str(exc)[:80]})
    table = pd.DataFrame(rows)
    valid = table.dropna(subset=["coherence"]) if "coherence" in table.columns else pd.DataFrame()
    if len(valid):
        best_k = int(valid.sort_values(["coherence", "k"], ascending=[False, True]).iloc[0]["k"])
    elif len(table):
        best_k = int(table.sort_values("perplexity").iloc[0]["k"])
    else:
        best_k = 3
    return table, best_k


def topics_to_frame(result: LdaResult, topn: int = 15) -> pd.DataFrame:
    """每主题一行：主题编号、top 词、词权重。"""
    rows = []
    for i, topic in enumerate(result.topics[:topn]):
        rows.append(
            {
                "主题": f"主题{i + 1}",
                "关键词": " ".join(w for w, _ in topic),
                "词权重": " ".join(f"{w}:{wgt:.4f}" for w, wgt in topic),
            }
        )
    return pd.DataFrame(rows)


def save_pyldavis(result: LdaResult, html_path: str | Path, title: str = "") -> str:
    """导出 pyLDAvis 交互式主题可视化 HTML（直接传入 sklearn LDA 矩阵，兼容 pyLDAvis 3.x）。"""
    import pyLDAvis

    topic_term = np.asarray(result.lda.components_, dtype=np.float64)
    topic_term = topic_term / np.clip(topic_term.sum(axis=1, keepdims=True), 1e-12, None)
    data = pyLDAvis.prepare(
        topic_term_dists=topic_term,
        doc_topic_dists=np.asarray(result.doc_topic, dtype=np.float64),
        doc_lengths=np.asarray(result.doc_lengths, dtype=np.float64),
        vocab=[str(v) for v in result.vocab],
        term_frequency=np.asarray(result.term_freq, dtype=np.float64),
        sort_topics=False,
        n_jobs=1,
    )
    # pyLDAvis 3.4 在部分 numpy/sklearn 组合下 PCoA 坐标会是 complex128（虚部为 0），需取实部再序列化
    coords = getattr(data, "topic_coordinates", None)
    if coords is not None and hasattr(coords, "columns"):
        for col in ("x", "y"):
            if col in coords.columns and np.iscomplexobj(coords[col].to_numpy()):
                coords[col] = np.real(coords[col].to_numpy(dtype=np.complex128))
    html = pyLDAvis.prepared_data_to_html(data)
    out = Path(html_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return str(out)


def keyword_overlap(words_a: list[str], words_b: list[str], topn: int = 10) -> dict:
    """两组主题关键词的集合重合度。"""
    a = set(words_a[:topn])
    b = set(words_b[:topn])
    if not a or not b:
        return {"overlap_ratio": 0.0, "jaccard": 0.0, "n_a": len(a), "n_b": len(b)}
    inter = len(a & b)
    return {
        "overlap_ratio": round(inter / min(len(a), len(b)), 4),
        "jaccard": round(inter / len(a | b), 4),
        "n_a": len(a),
        "n_b": len(b),
        "n_intersection": inter,
    }


def combine_topic_keywords(result: LdaResult, per_topic: int = 8) -> list[str]:
    """把各主题的 top 词合并为一个去重关键词列表（用于跨平台对比）。"""
    seen: list[str] = []
    for topic in result.topics:
        for w, _ in topic[:per_topic]:
            if w not in seen:
                seen.append(w)
    return seen
