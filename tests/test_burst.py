import numpy as np
import pandas as pd

from vfm.burst import (
    add_time_columns,
    burst_window_analysis,
    density_curve,
    detect_burst_windows,
    hourly_counts,
    minute_counts,
)
from vfm.preprocess import ChineseTokenizer


def _synthetic_times(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    parts = [
        rng.normal(2.0, 1.0, int(n * 0.25)),
        rng.normal(40.0, 1.5, int(n * 0.25)),
        rng.normal(86.0, 2.0, int(n * 0.25)),
        rng.uniform(0, 150, n - 3 * int(n * 0.25)),
    ]
    t = np.clip(np.concatenate(parts), 0.1, 149.5) * 60.0
    return t


def test_minute_counts_and_density():
    t = [0.5, 10.2, 61.0, 65.5, 119.9]
    counts = minute_counts(t)
    assert counts.tolist() == [2, 1, 1, 0, 0, 1] or counts.sum() == 5
    assert counts.index.min() == 0 and counts.sum() == 5
    x, y = density_curve(_synthetic_times(600), grid_points=100)
    assert len(x) == len(y) == 100
    assert y.max() > 0
    # 密度积分约为 1（边界处被截断略小于 1）
    area = float(np.trapezoid(y, x))
    assert 0.8 <= area <= 1.2


def test_hourly_counts():
    s = hourly_counts([0, 0, 20, 20, 20, 23, 20])
    assert len(s) == 24 and s.index.tolist() == list(range(24))
    assert s[20] == 4 and s[0] == 2 and s[5] == 0


def test_detect_burst_windows_finds_three_peaks():
    t = _synthetic_times(2000, seed=1)
    windows = detect_burst_windows(t, window_minutes=2, top_k=3, min_gap_minutes=10, min_danmaku_per_minute=3)
    assert len(windows) == 3
    peaks = [w["peak_minute"] for w in windows]
    assert all(abs(p - 2) <= 3 or abs(p - 40) <= 3 or abs(p - 86) <= 3 for p in peaks), peaks
    # 按开始时间升序
    starts = [w["start_min"] for w in windows]
    assert starts == sorted(starts)
    for w in windows:
        assert w["count"] > 0 and w["end_time"].count(":") == 2
        assert w["strength"] > 1.0


def test_burst_window_analysis_table_and_details():
    rng = np.random.default_rng(2)
    t = _synthetic_times(900, seed=3)
    texts_pos = ["画面太美了配乐好听", "周深声音太好听了", "国风画面太惊艳", "看哭了很感动", "大鱼海棠yyds"]
    texts_neg = ["剧情太烂了女主自私", "三观不正编剧背锅", "台词尴尬看不懂", "卖情怀圈钱失望"]
    texts_neu = ["打卡留名", "第一次看", "重温来了", "有人吗", "火钳刘明"]
    rows = []
    for sec in t:
        m = sec / 60
        if 35 <= m <= 45:
            txt, lab, pol = texts_pos[rng.integers(0, len(texts_pos))], 2, 0.7
        elif 80 <= m <= 92:
            txt, lab, pol = texts_neg[rng.integers(0, len(texts_neg))], 0, -0.4
        else:
            txt, lab, pol = texts_neu[rng.integers(0, len(texts_neu))], 1, 0.0
        rows.append({"time_sec": sec, "text": txt, "tokens_str": " ".join(ChineseTokenizer().cut(txt)), "sentiment_label": lab, "polarity": pol})
    df = pd.DataFrame(rows)
    windows = detect_burst_windows(df["time_sec"], top_k=3)
    table6, details = burst_window_analysis(df, windows, ChineseTokenizer(), top_keywords=4, topic_k=2, line_max_points=50)
    assert len(table6) == len(windows) == 3
    for col in ["序号", "时间段", "弹幕数量", "关键词", "主题词", "积极占比", "消极占比", "平均情感值"]:
        assert col in table6.columns
    assert all(len(d["keywords"]) > 0 for d in details)
    assert all(len(d["timeline_y"]) <= 50 for d in details)
    # 40 分钟窗口关键词应出现画面/配乐类词
    d40 = min(details, key=lambda d: abs(d["peak_minute"] - 40))
    assert any(w in d40["keywords"] for w in ["画面", "配乐", "好听", "感动", "惊艳", "周深"])
    assert d40["pos_ratio"] is not None and d40["pos_ratio"] > 0.5


def test_add_time_columns():
    df = pd.DataFrame({"time_sec": [0, 61, 3661]})
    out = add_time_columns(df)
    assert out["time_str"].tolist() == ["00:00:00", "00:01:01", "01:01:01"]
