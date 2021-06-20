import json
from pathlib import Path

import pandas as pd

from vfm.config import load_config
from vfm import pipeline


def test_full_pipeline_smoke_demo(tmp_path, project_root):
    cfg = load_config(project_root / "config.yaml", root=tmp_path)
    cfg["demo"] = {
        "bilibili_comments": 260,
        "bilibili_danmaku": 420,
        "tencent_comments": 140,
        "tencent_danmaku": 260,
    }
    cfg["models"]["bert"].update({"pretrained": False, "epochs": 1, "batch_size": 32, "max_len": 48})
    cfg["models"]["lstm"].update({"epochs": 1, "emb_dim": 32, "hidden_dim": 32})
    cfg["lda"].update({"max_iter": 8, "k_candidates": [2, 3]})
    cfg["burst"].update({"sentiment_line_max_points": 60})

    summary = pipeline.run_all(cfg, "demo")
    out = tmp_path / "outputs"
    proc = tmp_path / "data" / "processed"

    # 中间数据
    for name in ["comments_clean.csv", "danmaku_clean.csv", "labeled.csv", "predicted.csv"]:
        assert (proc / name).exists(), name
    pred = pd.read_csv(proc / "predicted.csv")
    for col in ["label", "snow_score", "second_label", "pred_label", "sentiment_label", "bert_pred", "lstm_pred", "pred_model"]:
        assert col in pred.columns, col
    assert pred["sentiment_label"].isin([0, 1, 2]).all()
    assert pred["bert_pred"].notna().all()

    # 表格
    tables = out / "tables"
    for name in [
        "table1_model_comparison.csv",
        "table2_comment_keywords.csv",
        "table3_danmaku_keywords.csv",
        "table4_topics_bilibili.csv",
        "table5_topics_tencent.csv",
        "table6_burst_keywords.csv",
        "k_selection.csv",
        "platform_overlap.csv",
        "annotation_queue.csv",
        "label_distribution.csv",
        "sentiment_distribution.csv",
    ]:
        assert (tables / name).exists(), name
    t1 = pd.read_csv(tables / "table1_model_comparison.csv")
    assert set(t1["数据"]) == {"弹幕", "评论"}
    assert "Bert" in t1.columns and "LSTM" in t1.columns

    # 图表与报告
    figs = out / "figures"
    for name in [
        "fig1_pipeline.png",
        "fig3_sentiment_pie.png",
        "fig6_danmaku_density.png",
        "fig7_hourly_bar.png",
        "fig8_burst_sentiment_grid.png",
    ]:
        assert (figs / name).exists() and (figs / name).stat().st_size > 1000, name
    assert list(figs.glob("ldavis_*.html")), "缺少 pyLDAvis html"
    report = out / "reports" / "report.html"
    assert report.exists() and (out / "reports" / "report.md").exists()
    html = report.read_text(encoding="utf-8")
    assert "data:image/png;base64," in html and "LDA" in html

    metrics = out / "metrics"
    for name in ["preprocess_stats.json", "label_stats.json", "train_summary.json", "analyze_summary.json", "burst_windows.json", "run_summary.json"]:
        assert (metrics / name).exists(), name
    an = json.loads((metrics / "analyze_summary.json").read_text(encoding="utf-8"))
    assert an["burst"]["windows"], "应检测到弹幕爆发窗口"
    assert an["platform_overlap"]["mean_overlap_ratio"] is not None
    assert summary["report"].endswith("report.html")
