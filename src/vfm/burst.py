"""弹幕集中爆发处理：分钟计数、核密度曲线、时段分布、爆发窗口检测与窗口内关键词/主题/情感分析。"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from vfm.keywords import count_keywords
from vfm.preprocess import ChineseTokenizer, LABEL_NAMES, make_tokenizer, time_sec_to_hms
from vfm.topics import fit_lda


def add_time_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "time_sec" in out.columns:
        out["time_sec"] = pd.to_numeric(out["time_sec"], errors="coerce")
        if "time_str" not in out.columns or out["time_str"].isna().all():
            out["time_str"] = out["time_sec"].map(lambda s: time_sec_to_hms(s) if pd.notna(s) else "")
    return out


def minute_counts(time_sec, max_minute: int | None = None) -> pd.Series:
    """按 1 分钟粒度统计弹幕数量，索引为 0..max_minute（含空分钟）。"""
    t = pd.to_numeric(pd.Series(time_sec), errors="coerce").dropna().clip(lower=0)
    if len(t) == 0:
        return pd.Series(dtype=int)
    minutes = np.floor(t / 60.0).astype(int)
    top = int(minutes.max()) if max_minute is None else int(max_minute)
    counts = minutes.value_counts().reindex(range(0, top + 1), fill_value=0).sort_index()
    counts.index.name = "minute"
    return counts.astype(int)


def density_curve(time_sec, grid_points: int = 240) -> tuple[np.ndarray, np.ndarray]:
    """弹幕出现时间的核密度估计曲线：x 为分钟，y 为密度（积分为 1）。"""
    t = pd.to_numeric(pd.Series(time_sec), errors="coerce").dropna().to_numpy(dtype=float) / 60.0
    if len(t) == 0:
        return np.array([0.0]), np.array([0.0])
    lo, hi = 0.0, float(max(t.max(), 1.0))
    grid = np.linspace(lo, hi, grid_points)
    if len(t) < 5 or np.allclose(t, t[0]):
        hist, edges = np.histogram(t, bins=min(20, max(2, grid_points)), range=(lo, hi), density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        return centers, hist
    try:
        from scipy.stats import gaussian_kde

        kde = gaussian_kde(t, bw_method="scott")
        return grid, kde(grid)
    except Exception:
        hist, edges = np.histogram(t, bins=30, range=(lo, hi), density=True)
        return 0.5 * (edges[:-1] + edges[1:]), hist


def hourly_counts(hours) -> pd.Series:
    """按 0~23 点统计数量。"""
    h = pd.to_numeric(pd.Series(hours), errors="coerce").dropna().astype(int)
    h = h[(h >= 0) & (h <= 23)]
    return h.value_counts().reindex(range(24), fill_value=0).sort_index().astype(int)


def detect_burst_windows(
    time_sec,
    window_minutes: int = 2,
    top_k: int = 3,
    min_gap_minutes: int = 10,
    min_danmaku_per_minute: float = 3.0,
    duration_minutes: float | None = None,
) -> list[dict]:
    """基于每分钟弹幕数量找集中爆发窗口。

    返回按开始时间升序排列的窗口列表，每项含 rank（强度排名）、peak_minute、start_min、end_min、
    start_time/end_time、count、peak_count、peak_smoothed、mean_per_min、strength。
    """
    counts = minute_counts(time_sec)
    if len(counts) == 0:
        return []
    total_min = int(counts.index.max()) + 1
    dur = float(duration_minutes) if duration_minutes else float(total_min)
    values = counts.to_numpy(dtype=float)
    smoothed = pd.Series(values).rolling(3, center=True, min_periods=1).mean().to_numpy()
    # 两端补 -1，让位于第 0/1 分钟（开场爆发）或结尾的峰也能被 find_peaks 识别
    padded = np.concatenate(([-1.0], smoothed, [-1.0]))
    raw_peaks, _ = find_peaks(padded, distance=max(1, int(min_gap_minutes)))
    peaks = [int(p) - 1 for p in raw_peaks if 0 <= int(p) - 1 < len(smoothed)]
    mean_per_min = float(values.mean()) if len(values) else 0.0
    threshold = max(float(min_danmaku_per_minute), mean_per_min * 1.5)
    candidates = [int(p) for p in peaks if smoothed[p] >= threshold]
    if not candidates:
        candidates = [int(np.argmax(smoothed))]

    ranked = sorted(candidates, key=lambda p: (-smoothed[p], p))[: int(top_k)]
    windows: list[dict] = []
    for strength_rank, peak in enumerate(ranked, start=1):
        start = max(0.0, peak - float(window_minutes))
        end = min(dur, peak + float(window_minutes) + 1.0)  # 含最后一分钟
        mask = (pd.to_numeric(pd.Series(time_sec), errors="coerce") >= start * 60) & (
            pd.to_numeric(pd.Series(time_sec), errors="coerce") < end * 60
        )
        windows.append(
            {
                "rank": strength_rank,
                "peak_minute": int(peak),
                "start_min": float(start),
                "end_min": float(end),
                "start_time": time_sec_to_hms(start * 60),
                "end_time": time_sec_to_hms(end * 60),
                "count": int(mask.sum()),
                "peak_count": int(values[peak]) if peak < len(values) else 0,
                "peak_smoothed": round(float(smoothed[peak]), 2),
                "mean_per_min": round(mean_per_min, 2),
                "strength": round(float(smoothed[peak]) / (mean_per_min + 1e-9), 2),
            }
        )
    windows.sort(key=lambda w: w["start_min"])
    for i, w in enumerate(windows, start=1):
        w["order"] = i
    return windows


def _short_hms(hms: str) -> str:
    """'00:37:00' → '37:00'；超过 1 小时保留完整 'HH:MM:SS'。"""
    if len(hms) == 8 and hms.startswith("00:"):
        return hms[3:]
    return hms


def window_mask(time_sec, start_min: float, end_min: float) -> pd.Series:
    t = pd.to_numeric(pd.Series(time_sec), errors="coerce")
    return (t >= start_min * 60) & (t < end_min * 60)


def burst_window_analysis(
    danmaku: pd.DataFrame,
    windows: list[dict],
    tokenizer: ChineseTokenizer | None = None,
    label_col: str = "sentiment_label",
    polarity_col: str = "polarity",
    top_keywords: int = 12,
    n_topic_words: int = 10,
    topic_k: int = 2,
    line_max_points: int = 120,
    random_state: int = 42,
) -> tuple[pd.DataFrame, list[dict]]:
    """对每个爆发窗口抽取关键词、LDA 主题词与情感统计，并输出逐条情感序列。

    返回 (table6 DataFrame, details list)，details 中带 `timeline`（用于图 8 折线）。
    """
    if tokenizer is None:
        tokenizer = make_tokenizer({})
    df = danmaku.copy()
    if "tokens_str" not in df.columns:
        text_col = "clean_text" if "clean_text" in df.columns else "text"
        df["tokens_str"] = df[text_col].fillna("").astype(str).map(tokenizer.segment)

    rows: list[dict] = []
    details: list[dict] = []
    for w in windows:
        sub = df[window_mask(df["time_sec"], w["start_min"], w["end_min"])].copy()
        texts = sub.get("clean_text", sub.get("text", pd.Series([""] * len(sub)))).fillna("").astype(str).tolist()
        kws = count_keywords(texts, tokenizer, topn=top_keywords) if texts else []
        topic_lines: list[str] = []
        if len(sub) >= 15:
            try:
                res = fit_lda(sub["tokens_str"].tolist(), k=min(topic_k, max(1, len(sub) // 8)), n_top_words=n_topic_words, max_iter=15, random_state=random_state, compute_coherence=False)
                topic_lines = [" ".join(wd for wd, _ in topic[:6]) for topic in res.topics]
            except Exception:
                topic_lines = []

        if label_col in sub.columns and len(sub):
            lab = pd.to_numeric(sub[label_col], errors="coerce")
            pos = float((lab == 2).mean())
            neg = float((lab == 0).mean())
            neu = float((lab == 1).mean())
        else:
            pos = neg = neu = float("nan")
        if polarity_col in sub.columns and len(sub):
            pol = pd.to_numeric(sub[polarity_col], errors="coerce").dropna()
            mean_pol = float(pol.mean()) if len(pol) else 0.0
            series = pol.tolist()
        else:
            mean_pol = 0.0
            series = []

        # 降采样折线点，避免窗口弹幕过多时图挤成一团
        if len(series) > line_max_points:
            idx = np.linspace(0, len(series) - 1, line_max_points).astype(int)
            series = [series[i] for i in idx]
            x_idx = idx.tolist()
        else:
            x_idx = list(range(len(series)))

        detail = {
            **w,
            "n_texts": len(texts),
            "keywords": [w_ for w_, _ in kws],
            "topic_lines": topic_lines,
            "pos_ratio": round(pos, 4) if pos == pos else None,
            "neg_ratio": round(neg, 4) if neg == neg else None,
            "neu_ratio": round(neu, 4) if neu == neu else None,
            "mean_polarity": round(mean_pol, 4),
            "timeline_x": x_idx,
            "timeline_y": [round(float(v), 4) for v in series],
        }
        details.append(detail)
        all_topics = " / ".join(topic_lines) if topic_lines else ""
        rows.append(
            {
                "序号": w["order"],
                "时间段": f"{_short_hms(w['start_time'])}~{_short_hms(w['end_time'])}",
                "峰值分钟": w["peak_minute"],
                "弹幕数量": w["count"],
                "峰值(条/分)": w["peak_count"],
                "爆发强度": w["strength"],
                "关键词": "、".join(d for d, _ in kws),
                "主题词": all_topics,
                "积极占比": f"{pos * 100:.1f}%" if pos == pos else "-",
                "消极占比": f"{neg * 100:.1f}%" if neg == neg else "-",
                "平均情感值": round(mean_pol, 4),
            }
        )
    table6 = pd.DataFrame(rows)
    return table6, details
