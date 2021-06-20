import pandas as pd

from vfm.demo_data import generate_demo_data, load_combined_dataset, load_platform_frames


def test_generate_demo_data_creates_files(tmp_path):
    paths = generate_demo_data(
        tmp_path, seed=7, bilibili_comments=400, bilibili_danmaku=800,
        tencent_comments=200, tencent_danmaku=300,
    )
    assert set(paths) == {
        "bilibili_comments", "bilibili_danmaku", "tencent_comments", "tencent_danmaku",
    }
    for name in paths:
        assert (tmp_path / "demo" / f"{name}.csv").exists()

    frames = load_platform_frames(tmp_path, "demo")
    assert set(frames) == set(paths)
    c = frames["bilibili_comments"]
    d = frames["bilibili_danmaku"]
    assert len(c) == 400 and len(d) == 800
    for col in ["platform", "type", "text", "time_sec", "time_str", "hour", "like_count", "video_id", "user", "gt_label"]:
        assert col in c.columns and col in d.columns
    assert set(c["platform"]) == {"bilibili"}
    # 有垃圾文本、有中立/正/负样本
    assert (c["gt_label"] == -1).sum() > 0
    assert set(c["gt_label"]) >= {-1, 0, 1, 2}
    # 弹幕时间落在电影时长内
    assert d["time_sec"].min() >= 0 and d["time_sec"].max() <= 150 * 60
    # 时间字符串格式 HH:MM:SS
    assert d["time_str"].str.match(r"^\d{2}:\d{2}:\d{2}$").all()


def test_danmaku_time_has_three_bursts(tmp_path):
    generate_demo_data(
        tmp_path, seed=11, bilibili_comments=100, bilibili_danmaku=4000,
        tencent_comments=50, tencent_danmaku=100,
    )
    d = load_platform_frames(tmp_path, "demo")["bilibili_danmaku"]
    minutes = (d["time_sec"] / 60).astype(int)
    counts = minutes.value_counts()
    peak_40 = counts.reindex(range(38, 43), fill_value=0).sum()
    peak_86 = counts.reindex(range(83, 90), fill_value=0).sum()
    baseline = counts.reindex(range(55, 75), fill_value=0).sum()
    assert peak_40 > baseline
    assert peak_86 > baseline


def test_load_combined_dataset_concats_platforms(tmp_path):
    generate_demo_data(
        tmp_path, seed=3, bilibili_comments=100, bilibili_danmaku=100,
        tencent_comments=60, tencent_danmaku=80,
    )
    cdf, ddf = load_combined_dataset(tmp_path, "demo")
    assert len(cdf) == 160 and len(ddf) == 180
    assert set(cdf["platform"]) == {"bilibili", "tencent"}
    assert set(ddf["type"]) == {"danmaku"}
