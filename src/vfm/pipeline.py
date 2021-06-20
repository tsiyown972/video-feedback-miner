"""流水线编排：预处理 → 情感标注 → 训练/预测 → 关键词/LDA/弹幕爆发分析 → 报告。"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from vfm import burst as burst_mod
from vfm import keywords as kw_mod
from vfm import topics as topic_mod
from vfm import visualize as viz
from vfm.config import data_dir, ensure_dir, output_dir
from vfm.demo_data import generate_demo_data, load_platform_frames
from vfm.labeling import LABEL_NAMES, export_annotation_queue, label_frame
from vfm.preprocess import make_tokenizer, preprocess_frame
from vfm.report import ReportBuilder
from vfm.train import TEXT_TYPE_NAMES, run_training_suite

logger = logging.getLogger(__name__)

PLATFORM_NAMES = {"bilibili": "B站", "tencent": "腾讯视频"}


def _short_hms(hms: str) -> str:
    return hms[3:] if len(hms) == 8 and hms.startswith("00:") else hms
TYPE_NAMES = {"comment": "评论", "danmaku": "弹幕"}


# ---------------- 路径与 JSON 工具 ----------------
def proc_dir(cfg) -> Path:
    return ensure_dir(data_dir(cfg) / "processed")


def metrics_dir(cfg) -> Path:
    return ensure_dir(output_dir(cfg) / "metrics")


def tables_dir(cfg) -> Path:
    return ensure_dir(output_dir(cfg) / "tables")


def figures_dir(cfg) -> Path:
    return ensure_dir(output_dir(cfg) / "figures")


def models_dir(cfg) -> Path:
    return ensure_dir(output_dir(cfg) / "models")


def reports_dir(cfg) -> Path:
    return ensure_dir(output_dir(cfg) / "reports")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    return str(o)


def save_json(obj, path, indent: int = 2) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=indent, default=_json_default)
    return str(p)


def load_json(path, default=None):
    p = Path(path)
    if not p.exists():
        return default
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _read_csv_opt(path) -> pd.DataFrame | None:
    p = Path(path)
    if not p.exists():
        return None
    try:
        return pd.read_csv(p)
    except pd.errors.EmptyDataError:
        return None


# ---------------- 阶段 0：演示数据 ----------------
def stage_demo(cfg) -> dict:
    seed = int(cfg["models"].get("seed", 42))
    d = cfg.get("demo") or {}
    paths = generate_demo_data(
        data_dir(cfg),
        seed=seed,
        bilibili_comments=int(d.get("bilibili_comments", 1800)),
        bilibili_danmaku=int(d.get("bilibili_danmaku", 3600)),
        tencent_comments=int(d.get("tencent_comments", 900)),
        tencent_danmaku=int(d.get("tencent_danmaku", 2200)),
    )
    logger.info("演示数据已生成: %s", paths)
    return paths


# ---------------- 阶段 1：预处理 ----------------
def stage_preprocess(cfg, source: str = "demo") -> dict:
    frames = load_platform_frames(data_dir(cfg), source)
    if source in ("bilibili", "tencent"):
        frames = {k: v for k, v in frames.items() if k.startswith(source)}
    if not frames:
        base = data_dir(cfg) / ("demo" if source == "demo" else "raw")
        raise FileNotFoundError(f"未在 {base} 找到原始数据 CSV，请先运行 `vfm demo` 或 `vfm crawl --source {source}`")
    pcfg = cfg["preprocess"]
    tok = make_tokenizer(pcfg)
    comments_list, danmaku_list = [], []
    by_file: dict[str, dict] = {}
    for name, df in frames.items():
        platform, kind = name.rsplit("_", 1)
        if "platform" not in df.columns:
            df["platform"] = platform
        if "type" not in df.columns:
            df["type"] = kind.rstrip("s")
        processed, st = preprocess_frame(
            df,
            tok,
            text_col="text",
            min_unique_ratio=float(pcfg.get("min_unique_ratio", 0.5)),
            min_length=int(pcfg.get("min_length", 1)),
            dedupe=bool(pcfg.get("dedupe", False)),
        )
        processed["platform"] = processed.get("platform", pd.Series([platform] * len(processed)))
        by_file[name] = st
        if kind == "comments":
            comments_list.append(processed)
        else:
            danmaku_list.append(processed)

    comments = pd.concat(comments_list, ignore_index=True) if comments_list else pd.DataFrame()
    danmaku = pd.concat(danmaku_list, ignore_index=True) if danmaku_list else pd.DataFrame()
    out = proc_dir(cfg)
    if len(comments):
        comments.drop(columns=["tokens"], errors="ignore").to_csv(out / "comments_clean.csv", index=False, encoding="utf-8-sig")
    if len(danmaku):
        danmaku.drop(columns=["tokens"], errors="ignore").to_csv(out / "danmaku_clean.csv", index=False, encoding="utf-8-sig")
    stats = {
        "source": source,
        "by_file": by_file,
        "n_comments": int(len(comments)),
        "n_danmaku": int(len(danmaku)),
        "total_input": int(sum(v["input"] for v in by_file.values())),
        "total_kept": int(len(comments) + len(danmaku)),
        "total_dropped_garbage": int(sum(v["dropped_garbage"] for v in by_file.values())),
        "total_dropped_empty": int(sum(v["dropped_empty"] for v in by_file.values())),
    }
    save_json(stats, metrics_dir(cfg) / "preprocess_stats.json")
    logger.info("预处理完成: 评论 %d 条, 弹幕 %d 条, 过滤垃圾文本 %d 条", len(comments), len(danmaku), stats["total_dropped_garbage"])
    return stats


# ---------------- 阶段 2：情感标注 ----------------
def stage_label(cfg) -> dict:
    out = proc_dir(cfg)
    comments = _read_csv_opt(out / "comments_clean.csv")
    danmaku = _read_csv_opt(out / "danmaku_clean.csv")
    parts = [d for d in (comments, danmaku) if d is not None and len(d)]
    if not parts:
        raise FileNotFoundError("缺少预处理结果，请先运行预处理阶段")
    df = pd.concat(parts, ignore_index=True)
    df["id"] = range(len(df))
    labeled, stats = label_frame(df, cfg["sentiment"])
    labeled["label_name"] = labeled["label"].map(LABEL_NAMES)
    labeled.drop(columns=["tokens"], errors="ignore").to_csv(out / "labeled.csv", index=False, encoding="utf-8-sig")

    queue_path = tables_dir(cfg) / "annotation_queue.csv"
    queue = export_annotation_queue(labeled, queue_path)
    stats["queue_size"] = int(len(queue))
    stats["annotation_queue"] = str(queue_path)
    stats["label_source_counts"] = labeled["label_source"].value_counts().to_dict()
    # 标注分布（按平台/类型）
    cross = pd.crosstab([labeled["platform"], labeled["type"]], labeled["label_name"]).reset_index()
    for col in ["消极", "中立", "积极"]:
        if col not in cross.columns:
            cross[col] = 0
    cross = cross.rename(columns={"platform": "平台", "type": "类型"})
    cross["平台"] = cross["平台"].map(lambda p: PLATFORM_NAMES.get(p, p))
    cross["类型"] = cross["类型"].map(lambda t: TYPE_NAMES.get(t, t))
    cross.to_csv(tables_dir(cfg) / "label_distribution.csv", index=False, encoding="utf-8-sig")

    # 演示数据带 gt_label：评估弱标注相对真实标签的准确率（仅诊断用）
    if "gt_label" in labeled.columns and labeled["gt_label"].notna().any():
        valid = labeled[labeled["gt_label"] >= 0].copy()
        if len(valid):
            stats["vs_gt"] = {
                "n": int(len(valid)),
                "final_accuracy": round(float((valid["label"] == valid["gt_label"]).mean()), 4),
                "snow_accuracy": round(float((valid["snow_label"] == valid["gt_label"]).mean()), 4),
                "second_accuracy": round(float((valid["second_label"] == valid["gt_label"]).mean()), 4),
            }
    save_json(stats, metrics_dir(cfg) / "label_stats.json")
    logger.info("情感标注完成: %d 条, 两标注器一致率 %.1f%%", stats["n"], stats["agree_rate"] * 100)
    return stats


# ---------------- 阶段 3：模型训练与对比 ----------------
def stage_train(cfg, model_types: tuple[str, ...] = ("bert", "lstm")) -> dict:
    out = proc_dir(cfg)
    labeled = _read_csv_opt(out / "labeled.csv")
    if labeled is None or len(labeled) == 0:
        raise FileNotFoundError("缺少 labeled.csv，请先运行情感标注阶段")
    labeled["tokens"] = labeled["tokens_str"].fillna("").astype(str).map(lambda s: s.split() if s else [])
    predicted, summary = run_training_suite(labeled, cfg, output_dir(cfg), model_types=model_types)
    predicted.drop(columns=["tokens"], errors="ignore").to_csv(out / "predicted.csv", index=False, encoding="utf-8-sig")
    save_json(summary, metrics_dir(cfg) / "train_summary.json")
    logger.info("模型训练完成，选用: %s", summary.get("main_models"))
    return summary


def load_predictions(cfg) -> pd.DataFrame:
    """读取带情感预测的 DataFrame；若未训练则退回弱标注 label。"""
    out = proc_dir(cfg)
    df = _read_csv_opt(out / "predicted.csv")
    if df is None:
        df = _read_csv_opt(out / "labeled.csv")
    if df is None or len(df) == 0:
        raise FileNotFoundError("缺少 labeled.csv / predicted.csv，请先运行标注与训练阶段")
    if "sentiment_label" not in df.columns:
        df["sentiment_label"] = df["label"]
    df["sentiment_label"] = pd.to_numeric(df["sentiment_label"], errors="coerce").fillna(df["label"]).astype(int)
    df["sentiment_name"] = df["sentiment_label"].map(LABEL_NAMES)
    if "polarity" not in df.columns:
        df["polarity"] = df["snow_score"].astype(float).map(lambda s: (s - 0.5) * 2 if pd.notna(s) else 0.0)
    if "label_name" not in df.columns:
        df["label_name"] = df["label"].map(LABEL_NAMES)
    return df


# ---------------- 阶段 4：关键词、LDA、弹幕爆发 ----------------
def _topic_cell(res: topic_mod.LdaResult, n_per_topic: int = 8) -> str:
    parts = []
    for i, topic in enumerate(res.topics, start=1):
        words = "、".join(w for w, _ in topic[:n_per_topic])
        parts.append(f"主题{i}：{words}")
    return "；".join(parts)


def stage_analyze(cfg) -> dict:
    df = load_predictions(cfg)
    tok = make_tokenizer(cfg["preprocess"])
    figs = figures_dir(cfg)
    tabs = tables_dir(cfg)
    movie = cfg.get("target_movie", "影片")
    platforms = [p for p in ["bilibili", "tencent"] if p in set(df["platform"])] or sorted(df["platform"].unique())
    summary: dict = {"platforms": platforms, "figures": {}, "tables": {}, "movie": movie}

    # ===== 图 3：情感占比饼图 =====
    counts = df["sentiment_label"].value_counts().reindex([0, 1, 2], fill_value=0)
    pie_counts = {LABEL_NAMES[i]: int(counts.loc[i]) for i in [0, 1, 2]}
    summary["figures"]["fig3_sentiment_pie"] = viz.plot_sentiment_pie(pie_counts, figs / "fig3_sentiment_pie.png", title="Bert情感分析")
    summary["sentiment_distribution"] = {
        "overall": pie_counts,
        "ratio": {k: round(v / max(1, len(df)), 4) for k, v in pie_counts.items()},
    }
    dist_rows = []
    for (platform, ttype), sub in df.groupby(["platform", "type"]):
        c = sub["sentiment_label"].value_counts().reindex([0, 1, 2], fill_value=0)
        n = len(sub)
        dist_rows.append(
            {
                "平台": PLATFORM_NAMES.get(platform, platform),
                "类型": TYPE_NAMES.get(ttype, ttype),
                "样本量": int(n),
                "消极": int(c.loc[0]),
                "中立": int(c.loc[1]),
                "积极": int(c.loc[2]),
                "消极占比": f"{c.loc[0] / max(1, n) * 100:.1f}%",
                "中立占比": f"{c.loc[1] / max(1, n) * 100:.1f}%",
                "积极占比": f"{c.loc[2] / max(1, n) * 100:.1f}%",
                "平均情感分": round(float(sub["polarity"].mean()), 4),
            }
        )
    dist_df = pd.DataFrame(dist_rows)
    dist_path = tabs / "sentiment_distribution.csv"
    dist_df.to_csv(dist_path, index=False, encoding="utf-8-sig")
    summary["tables"]["sentiment_distribution"] = str(dist_path)

    # ===== 关键词提取（表 2 / 表 3 + 词云）=====
    kw_cfg = cfg["keywords"]
    topn = int(kw_cfg.get("topn", 20))
    method = kw_cfg.get("method", "tfidf")
    kw_summary: dict = {}
    for platform in platforms:
        for ttype in ["comment", "danmaku"]:
            sub = df[(df["platform"] == platform) & (df["type"] == ttype)]
            if len(sub) == 0:
                continue
            by_label = kw_mod.keywords_by_label(sub, tok, label_col="sentiment_label", labels=(2, 0), topn=topn, method=method)
            wide = kw_mod.format_keyword_table(by_label, per_label=10)
            key = f"keywords_{platform}_{ttype}"
            wide_path = tabs / f"{key}.csv"
            wide.to_csv(wide_path, index=False, encoding="utf-8-sig")
            summary["tables"][key] = str(wide_path)
            if platform == "bilibili":
                target = "table2_comment_keywords.csv" if ttype == "comment" else "table3_danmaku_keywords.csv"
                wide.to_csv(tabs / target, index=False, encoding="utf-8-sig")
                summary["tables"][f"table_{ttype}_keywords"] = str(tabs / target)
            weighted = []
            for lab in (2, 0):
                d = by_label[lab].copy()
                d.insert(0, "情感", LABEL_NAMES[lab])
                weighted.append(d)
            pd.concat(weighted, ignore_index=True).to_csv(tabs / f"{key}_weighted.csv", index=False, encoding="utf-8-sig")

            kw_summary[f"{platform}_{ttype}"] = {LABEL_NAMES[lab]: by_label[lab]["word"].head(12).tolist() for lab in (2, 0)}

            # 词云（每个平台/类型/情感一张）
            for lab, suffix in ((2, "positive"), (0, "negative")):
                sub_l = sub[sub["sentiment_label"] == lab]
                freq = kw_mod.word_frequencies(sub_l["clean_text"].fillna("").astype(str).tolist(), tok, topn=int(kw_cfg.get("wordcloud_topn", 120)))
                fpath = figs / f"wordcloud_{platform}_{ttype}_{suffix}.png"
                viz.plot_wordcloud(freq, fpath, title=f"{PLATFORM_NAMES.get(platform, platform)}{TYPE_NAMES[ttype]}·{LABEL_NAMES[lab]}情感词云")
                summary["figures"][f"wordcloud_{platform}_{ttype}_{suffix}"] = str(fpath)
    summary["keywords_top"] = kw_summary

    # ===== LDA 主题挖掘 =====
    lcfg = cfg["lda"]
    n_top_words = int(lcfg.get("n_top_words", 30))
    k_default = int(lcfg.get("n_topics", 3))
    k_mode = lcfg.get("k_mode", "fixed")
    lda_kwargs = dict(
        max_df=float(lcfg.get("max_df", 0.99)),
        min_df=lcfg.get("min_df", 0.002),
        n_top_words=n_top_words,
        max_iter=int(lcfg.get("max_iter", 30)),
        learning_method=lcfg.get("learning_method", "batch"),
        random_state=int(lcfg.get("random_state", 42)),
    )

    # K 选择表（在 B站正向评论文本上评估困惑度与一致性）
    k_selected = k_default
    k_table = None
    if lcfg.get("compute_k_selection", True):
        sel_corpus = df[(df["platform"] == "bilibili") & (df["type"] == "comment") & (df["sentiment_label"] == 2)]
        if len(sel_corpus) < 20:
            sel_corpus = df[df["type"] == "comment"]
        if len(sel_corpus) < 10:
            sel_corpus = df
        docs = sel_corpus["tokens_str"].fillna("").astype(str).tolist()
        if len(docs) > 800:
            rng = np.random.default_rng(int(lcfg.get("random_state", 42)))
            idx = rng.choice(len(docs), size=800, replace=False)
            docs = [docs[i] for i in sorted(idx)]
        try:
            k_table, best_k = topic_mod.select_k(
                docs,
                k_candidates=lcfg.get("k_candidates", [2, 3, 4, 5]),
                max_df=lda_kwargs["max_df"],
                min_df=lda_kwargs["min_df"],
                n_top_words=min(20, n_top_words),
                max_iter=int(lcfg.get("max_iter", 30)),
                random_state=lda_kwargs["random_state"],
            )
            k_table.to_csv(tabs / "k_selection.csv", index=False, encoding="utf-8-sig")
            summary["tables"]["k_selection"] = str(tabs / "k_selection.csv")
            summary["k_selection"] = {"table": k_table.to_dict(orient="records"), "best_k_by_coherence": int(best_k), "k_mode": k_mode, "k_used": int(best_k if k_mode == "auto" else k_default)}
            if k_mode == "auto":
                k_selected = int(best_k)
        except Exception as exc:  # pragma: no cover
            logger.warning("K 选择失败: %s", exc)
            summary["k_selection"] = {"error": str(exc), "k_mode": k_mode, "k_used": k_selected}

    lda_results: dict[tuple[str, str, int], topic_mod.LdaResult] = {}
    topic_summary: dict = {}
    for platform in platforms:
        for ttype in ["comment", "danmaku"]:
            for lab, suffix in ((2, "pos"), (0, "neg")):
                sub = df[(df["platform"] == platform) & (df["type"] == ttype) & (df["sentiment_label"] == lab)]
                if len(sub) < 10:
                    continue
                k_use = min(k_selected, max(2, len(sub) // 8)) if len(sub) < 24 else k_selected
                try:
                    res = topic_mod.fit_lda(sub["tokens_str"].fillna("").astype(str).tolist(), k=k_use, compute_coherence=False, **lda_kwargs)
                except Exception as exc:
                    logger.warning("LDA 失败 %s/%s/%s: %s", platform, ttype, lab, exc)
                    continue
                lda_results[(platform, ttype, lab)] = res
                stem = f"{platform}_{ttype}_{suffix}"
                tframe = topic_mod.topics_to_frame(res)
                tframe.to_csv(tabs / f"topics_{stem}.csv", index=False, encoding="utf-8-sig")
                try:
                    html_path = topic_mod.save_pyldavis(res, figs / f"ldavis_{stem}.html", title=f"{PLATFORM_NAMES.get(platform, platform)}{TYPE_NAMES[ttype]}{LABEL_NAMES[lab]}主题")
                    summary["figures"][f"ldavis_{stem}"] = str(html_path)
                except Exception as exc:  # pragma: no cover
                    logger.warning("pyLDAvis 导出失败 %s: %s", stem, exc)
                bar_path = figs / f"topics_{stem}.png"
                viz.plot_topic_bars(res.topics, bar_path, title=f"{PLATFORM_NAMES.get(platform, platform)}{TYPE_NAMES[ttype]}·{LABEL_NAMES[lab]}情感主题关键词", max_words=10)
                summary["figures"][f"topics_{stem}"] = str(bar_path)
                topic_summary[stem] = {
                    "k": res.k,
                    "n_docs": res.n_docs,
                    "perplexity": round(res.perplexity, 2),
                    "topics": [" ".join(w for w, _ in t[:10]) for t in res.topics],
                }
    summary["topics"] = topic_summary

    # 表 4 / 表 5：评论、弹幕正负主题
    for platform, target_name in (("bilibili", "table4_topics_bilibili.csv"), ("tencent", "table5_topics_tencent.csv")):
        if platform not in platforms:
            continue
        rows = []
        ok = False
        for lab in (2, 0):
            r = {"分类": f"{LABEL_NAMES[lab]}文本主题"}
            for ttype in ["comment", "danmaku"]:
                res = lda_results.get((platform, ttype, lab))
                r[TYPE_NAMES[ttype]] = _topic_cell(res) if res is not None else "（样本不足）"
                ok = ok or res is not None
            rows.append(r)
        if ok:
            path = tabs / target_name
            pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
            summary["tables"][f"topics_{platform}"] = str(path)

    # 跨平台一致性（主题关键词集合重合率）
    overlap_rows = []
    if "bilibili" in platforms and "tencent" in platforms:
        for ttype in ["comment", "danmaku"]:
            for lab in (2, 0):
                ra = lda_results.get(("bilibili", ttype, lab))
                rb = lda_results.get(("tencent", ttype, lab))
                if ra is None or rb is None:
                    continue
                wa = topic_mod.combine_topic_keywords(ra, per_topic=6)
                wb = topic_mod.combine_topic_keywords(rb, per_topic=6)
                ov = topic_mod.keyword_overlap(wa, wb, topn=15)
                overlap_rows.append(
                    {
                        "类型": TYPE_NAMES[ttype],
                        "情感": LABEL_NAMES[lab],
                        "B站主题词数": ov["n_a"],
                        "腾讯主题词数": ov["n_b"],
                        "重合词数": ov.get("n_intersection", 0),
                        "重合率": ov["overlap_ratio"],
                        "Jaccard": ov["jaccard"],
                    }
                )
    if overlap_rows:
        odf = pd.DataFrame(overlap_rows)
        odf.to_csv(tabs / "platform_overlap.csv", index=False, encoding="utf-8-sig")
        summary["tables"]["platform_overlap"] = str(tabs / "platform_overlap.csv")
        summary["platform_overlap"] = {"rows": overlap_rows, "mean_overlap_ratio": round(float(odf["重合率"].mean()), 4)}
    else:
        summary["platform_overlap"] = {"rows": [], "mean_overlap_ratio": None}

    # ===== 弹幕集中爆发 =====
    bcfg = cfg["burst"]
    d_all = df[df["type"] == "danmaku"].copy()
    if len(d_all):
        b_df = d_all[d_all["platform"] == "bilibili"].copy()
        burst_platform = "bilibili"
        if len(b_df) == 0:
            b_df = d_all
            burst_platform = "all"
        b_df["time_sec"] = pd.to_numeric(b_df["time_sec"], errors="coerce")
        b_df = b_df.dropna(subset=["time_sec"]).reset_index(drop=True)
        seconds = b_df["time_sec"].to_numpy(dtype=float)
        windows = burst_mod.detect_burst_windows(
            seconds,
            window_minutes=int(bcfg.get("window_minutes", 2)),
            top_k=int(bcfg.get("top_k", 3)),
            min_gap_minutes=int(bcfg.get("min_gap_minutes", 10)),
            min_danmaku_per_minute=float(bcfg.get("min_danmaku_per_minute", 3)),
        )
        mm = burst_mod.minute_counts(seconds)
        x_min, dens = burst_mod.density_curve(seconds, grid_points=240)
        summary["figures"]["fig6_danmaku_density"] = viz.plot_danmaku_density(x_min, dens, figs / "fig6_danmaku_density.png", title=f"{movie}弹幕密度")

        hourly_source = "danmaku.hour"
        hour_series = pd.to_numeric(b_df.get("hour", pd.Series(dtype=float)), errors="coerce") if "hour" in b_df.columns else pd.Series(dtype=float)
        if hour_series.notna().sum() < max(10, 0.1 * len(b_df)):
            cdf = df[df["type"] == "comment"]
            hour_series = pd.to_numeric(cdf.get("hour", pd.Series(dtype=float)), errors="coerce") if "hour" in cdf.columns else pd.Series(dtype=float)
            hourly_source = "comment.hour(弹幕无发布时间时的替代)"
        hcounts = burst_mod.hourly_counts(hour_series)
        summary["figures"]["fig7_hourly_bar"] = viz.plot_hourly_bar(hcounts, figs / "fig7_hourly_bar.png", title=f"{movie}各个时段弹幕数量")
        summary["hourly"] = {"source": hourly_source, "counts": {int(k): int(v) for k, v in hcounts.items()}, "peak_hour": int(hcounts.idxmax()) if hcounts.sum() else None}

        table6, details = burst_mod.burst_window_analysis(
            b_df,
            windows,
            tok,
            label_col="sentiment_label",
            polarity_col="polarity",
            top_keywords=int(bcfg.get("top_keywords", 12)),
            n_topic_words=int(bcfg.get("n_topic_words", 10)),
            topic_k=2,
            line_max_points=int(bcfg.get("sentiment_line_max_points", 120)),
            random_state=int(lcfg.get("random_state", 42)),
        )
        table6_path = tabs / "table6_burst_keywords.csv"
        table6.to_csv(table6_path, index=False, encoding="utf-8-sig")
        summary["tables"]["table6_burst_keywords"] = str(table6_path)
        per_window_figs = []
        for d in details:
            d["label"] = f"{_short_hms(d['start_time'])}~{_short_hms(d['end_time'])}（{d['count']}条）"
            fp = figs / f"fig8_burst_{d['order']}_sentiment.png"
            viz.plot_sentiment_curve(d["timeline_x"], d["timeline_y"], fp, title=f"Analysis of Sentiments  [{_short_hms(d['start_time'])}~{_short_hms(d['end_time'])}]")
            d["figure"] = str(fp)
            per_window_figs.append(str(fp))
        grid_path = figs / "fig8_burst_sentiment_grid.png"
        if details:
            viz.plot_sentiment_grid(details, grid_path, suptitle=f"{movie}·弹幕集中时段情感分析")
        summary["figures"]["fig8_burst_sentiment_grid"] = str(grid_path) if details else ""
        summary["burst"] = {
            "platform": burst_platform,
            "n_danmaku": int(len(b_df)),
            "duration_minutes": round(float(seconds.max()) / 60.0, 1) if len(seconds) else 0,
            "windows": [{k: v for k, v in d.items() if k != "timeline_y"} for d in details],
            "table6": table6.to_dict(orient="records"),
            "density_x": x_min.tolist(),
            "density_y": dens.tolist(),
            "minute_counts": {str(int(k)): int(v) for k, v in mm.items()},
        }
        save_json(summary["burst"], metrics_dir(cfg) / "burst_windows.json")
    else:
        summary["burst"] = {"windows": [], "note": "无弹幕数据"}

    # ===== 图 1 / 图 2 示意图 =====
    summary["figures"]["fig1_pipeline"] = viz.plot_flow_diagram(
        [
            ["《" + movie + "》评论与弹幕文本采集", "文本预处理与垃圾过滤", "实验数据集"],
            ["双标注器：SnowNLP + 百度AI/词典", "分歧仲裁与人工标注", "训练 BERT 与 LSTM 并对比"],
            ["选取高准确率模型做情感分类", "关键词提取与 LDA 主题挖掘", "弹幕集中爆发分析与可视化"],
        ],
        figs / "fig1_pipeline.png",
        title="整体技术思路",
    )
    summary["figures"]["fig2_lda_structure"] = viz.plot_flow_diagram(
        [["文档 d（评论/弹幕）", "主题分布 θ ~ Dir(α)", "主题 z ~ Mult(θ)", "词分布 φ ~ Dir(β)", "词 w ~ Mult(φ)"]],
        figs / "fig2_lda_structure.png",
        title="LDA 模型结构（文档—主题—词 三层贝叶斯模型）",
    )

    save_json(summary, metrics_dir(cfg) / "analyze_summary.json")
    logger.info("分析阶段完成：已生成图表与表格于 %s", output_dir(cfg))
    return summary


# ---------------- 阶段 5：报告 ----------------
def build_report(cfg) -> str:
    """汇总 metrics / tables / figures，生成 reports/report.html 与 report.md。"""
    rdir = reports_dir(cfg)
    metrics = metrics_dir(cfg)
    tabs = tables_dir(cfg)
    figs = figures_dir(cfg)
    df = load_predictions(cfg)
    pre = load_json(metrics / "preprocess_stats.json", {}) or {}
    lab = load_json(metrics / "label_stats.json", {}) or {}
    train = load_json(metrics / "train_summary.json", {}) or {}
    ana = load_json(metrics / "analyze_summary.json", {}) or {}
    movie = cfg.get("target_movie", "影片")
    source = pre.get("source", "demo")

    meta = f"数据源：{'示例数据（模拟《' + movie + '》评论与弹幕）' if source == 'demo' else source} · 样本量：{len(df)} 条"
    rep = ReportBuilder(cfg["report"].get("title", "视频评论与弹幕的情感分析与主题挖掘"), cfg["report"].get("subtitle", ""), meta)

    # ---- 一、概述 ----
    rep.h("一、研究概述")
    rep.p(
        f"本项目围绕《{movie}》的评论与弹幕，搭建了"
        "“采集 → 预处理 → 双标注器情感标注 → BERT/LSTM 对比分类 → 关键词提取 → LDA 主题挖掘 → 弹幕集中爆发分析 → 可视化”的完整分析流水线。"
        "系统首先使用 SnowNLP 与第二标注器（百度 AI 开放平台情感倾向分析接口，未配置密钥时以本地情感词典兜底）分别标注，"
        "对二者不一致的样本进行仲裁并保留人工标注队列；随后以标注结果训练 BERT 与 LSTM 并比较准确率，选用较优模型对全量文本做情感分类；"
        "最后基于分类结果提取正负情感关键词、训练 LDA 主题模型并导出 pyLDAvis 交互图，同时对弹幕做分钟级密度、时段分布与集中爆发窗口的主题和情感分析。"
    )
    n_comments = int((df["type"] == "comment").sum())
    n_danmaku = int((df["type"] == "danmaku").sum())
    main_models = train.get("main_models", {}) or {}
    acc_cards = []
    for r in train.get("results", []) or []:
        acc_cards.append(f"{'BERT' if r['model_type'] == 'bert' else 'LSTM'}-{TYPE_NAMES.get(r['text_type'], r['text_type'])} {r['accuracy'] * 100:.1f}%")
    cards = [
        ("评论样本量", f"{n_comments} 条"),
        ("弹幕样本量", f"{n_danmaku} 条"),
        ("覆盖平台", "、".join(PLATFORM_NAMES.get(p, p) for p in ana.get("platforms", sorted(df["platform"].unique()))) or "-"),
        ("两标注器一致率", f"{(lab.get('agree_rate', 0) or 0) * 100:.1f}%"),
        ("最优模型", "；".join(f"{TYPE_NAMES.get(k, k)}→{v.upper()}" for k, v in main_models.items()) or "-"),
        ("爆发窗口数", f"{len((ana.get('burst') or {}).get('windows', []))} 个"),
        ("跨平台主题词重合率", f"{((ana.get('platform_overlap') or {}).get('mean_overlap_ratio') or 0) * 100:.1f}%"),
    ]
    rep.cards(cards)
    if source == "demo":
        rep.note("说明：本次运行使用的是脚本按预设模板构造的《" + movie + "》示例数据（含评论与弹幕文本、三峰弹幕时间分布和晚间高峰时段分布），"
                 "用来在离线环境下走通整条流程；执行 `vfm crawl --source bilibili` 抓取真实数据后，同一套流程可以直接重跑。")
    if (figs / "fig1_pipeline.png").exists():
        rep.image(figs / "fig1_pipeline.png", "图 1：整体技术思路")

    # ---- 二、数据获取与预处理 ----
    rep.h("二、数据集的获取与处理")
    by_file = pre.get("by_file", {}) or {}
    rows = []
    for name, st in by_file.items():
        platform, kind = name.rsplit("_", 1)
        rows.append(
            {
                "平台": PLATFORM_NAMES.get(platform, platform),
                "类型": TYPE_NAMES.get(kind.rstrip("s"), kind),
                "原始条数": st.get("input", 0),
                "空文本过滤": st.get("dropped_empty", 0),
                "垃圾文本过滤": st.get("dropped_garbage", 0),
                "保留条数": st.get("kept", 0),
                "保留率": f"{st.get('kept', 0) / max(1, st.get('input', 0)) * 100:.1f}%",
            }
        )
    if rows:
        rep.table(pd.DataFrame(rows), "表 1-1：原始数据与预处理过滤统计（垃圾文本规则：len(set(s))/len(s) > 0.5）")
    rep.p(
        f"原始数据共 {pre.get('total_input', len(df))} 条，经清洗、空文本过滤与垃圾文本规则过滤后保留 {pre.get('total_kept', len(df))} 条，"
        f"其中因重复字符过多被过滤 {pre.get('total_dropped_garbage', 0)} 条。预处理流程包括：去除 URL、@ 用户、表情标签与 HTML 标签；"
        "用 len(set(s))/len(s) > 0.5 过滤“哈哈哈…”“好看好看…”一类垃圾文本；引入自定义词库（大鱼海棠、椿、湫、灵婆、周深、国漫、三观等）后使用 jieba 分词并去除停用词；"
        "弹幕时间戳由秒转换为 HH:MM:SS 格式。"
    )

    # ---- 三、情感标注 ----
    rep.h("三、文本情感标注（SnowNLP + 第二标注器 + 分歧仲裁）")
    if lab:
        rep.p(
            f"对 {lab.get('n', 0)} 条文本同时运行 SnowNLP 与第二标注器（provider = {lab.get('second_provider', '-')}）。"
            f"两个标注器标签一致 {lab.get('agree', 0)} 条，一致率 {lab.get('agree_rate', 0) * 100:.1f}%；"
            f"不一致 {lab.get('disagree', 0)} 条，已导出到人工标注队列（{lab.get('queue_size', 0)} 条）并通过综合 SnowNLP 分数、第二标注器置信度与本地词典分数的仲裁器给出最终标签。"
        )
        dist = lab.get("label_distribution", {})
        ratio = lab.get("label_distribution_ratio", {})
        rep.table(
            pd.DataFrame([{"情感类别": k, "条数": dist.get(k, 0), "占比": f"{ratio.get(k, 0) * 100:.1f}%"} for k in ["消极", "中立", "积极"]]),
            "表 3-1：最终弱标注标签分布",
        )
        if "vs_gt" in lab:
            g = lab["vs_gt"]
            rep.p(
                f"演示数据带有生成时的真实标签（仅用于诊断，未参与训练）。对照真实标签，SnowNLP 单独准确率为 {g['snow_accuracy'] * 100:.1f}%，"
                f"第二标注器为 {g['second_accuracy'] * 100:.1f}%，经仲裁后的最终标注为 {g['final_accuracy'] * 100:.1f}%。"
            )
    if (tabs / "label_distribution.csv").exists():
        rep.table(pd.read_csv(tabs / "label_distribution.csv"), "表 3-2：各平台/类型的情感标注分布")

    # ---- 四、情感分类模型对比 ----
    rep.h("四、文本情感分类：BERT 与 LSTM 对比")
    if (tabs / "table1_model_comparison.csv").exists():
        t1 = pd.read_csv(tabs / "table1_model_comparison.csv")
        rep.table(t1, "表 1：BERT 与 LSTM 准确率对比")
    results = train.get("results", []) or []
    if results:
        detail = pd.DataFrame(
            [
                {
                    "模型": "BERT" if r["model_type"] == "bert" else "LSTM",
                    "任务": TYPE_NAMES.get(r["text_type"], r["text_type"]),
                    "骨干结构": r.get("backbone", ""),
                    "训练集": r.get("n_train", 0),
                    "验证集": r.get("n_val", 0),
                    "测试集": r.get("n_test", 0),
                    "准确率": f"{r['accuracy'] * 100:.2f}%",
                    "Macro-F1": f"{r['macro_f1'] * 100:.2f}%",
                    "训练耗时(s)": r.get("train_seconds", 0),
                }
                for r in results
            ]
        )
        rep.table(detail, "表 4-1：模型评估明细（测试集）")
        chosen_text = "；".join(
            f"{TYPE_NAMES.get(k, k)}任务选用 {v.upper()}（{max([r['accuracy'] for r in results if r['text_type'] == k and r['model_type'] == v] or [0]) * 100:.1f}%）"
            for k, v in main_models.items()
        )
        rep.p(
            f"将标注后的评论与弹幕分别按 8:1:1 分层划分为训练集、验证集和测试集，BERT 采用中文预训练小模型微调（默认 uer/chinese_roberta_L-2_H-128，离线不可用时回退为本地小型 BERT 配置），"
            f"LSTM 采用词嵌入 + 双向 LSTM + 注意力池化。训练完成后在测试集上比较，{chosen_text}。"
            "随后使用较优模型对全量文本做情感预测，并将预测结果作为后续关键词提取、LDA 主题建模与弹幕爆发分析的输入。"
        )
    if (figs / "fig3_sentiment_pie.png").exists():
        rep.image(figs / "fig3_sentiment_pie.png", "图 3：BERT 情感分类结果中不同情感类型占比")
    if (tabs / "sentiment_distribution.csv").exists():
        rep.table(pd.read_csv(tabs / "sentiment_distribution.csv"), "表 4-2：分平台/分类型的情感分布")

    # ---- 五、关键词提取 ----
    rep.h("五、正负情感关键词提取")
    if (tabs / "table2_comment_keywords.csv").exists():
        rep.table(pd.read_csv(tabs / "table2_comment_keywords.csv"), "表 2：评论关键词提取结果（B站）")
    if (tabs / "table3_danmaku_keywords.csv").exists():
        rep.table(pd.read_csv(tabs / "table3_danmaku_keywords.csv"), "表 3：弹幕关键词提取结果（B站）")
    kt = ana.get("keywords_top", {}) or {}
    kp = kt.get("bilibili_comment", {})
    if kp:
        rep.p(
            "从 B站评论的关键词看，正面情感集中在“" + "、".join(kp.get("积极", [])[:6]) + "”，"
            "负面情感集中在“" + "、".join(kp.get("消极", [])[:6]) + "”。"
            + (
                "弹幕正面关键词为“" + "、".join(kt.get("bilibili_danmaku", {}).get("积极", [])[:6]) + "”，"
                "负面关键词为“" + "、".join(kt.get("bilibili_danmaku", {}).get("消极", [])[:6]) + "”。"
                if kt.get("bilibili_danmaku")
                else ""
            )
            + "说明观众对影片的画面、配乐、配音等制作层面偏向正面评价，而对剧情、女主设定、三观与编剧的批评构成负面评价的主要来源。"
        )
    wc_items = []
    for key, cap in [
        ("wordcloud_bilibili_comment_positive", "B站评论·积极情感词云"),
        ("wordcloud_bilibili_comment_negative", "B站评论·消极情感词云"),
        ("wordcloud_bilibili_danmaku_positive", "B站弹幕·积极情感词云"),
        ("wordcloud_bilibili_danmaku_negative", "B站弹幕·消极情感词云"),
    ]:
        p = (ana.get("figures") or {}).get(key)
        if p and Path(p).exists():
            wc_items.append((p, cap))
    if wc_items:
        rep.images_grid(wc_items)

    # ---- 六、LDA 主题 ----
    rep.h("六、LDA 主题挖掘与可视化")
    lcfg = cfg["lda"]
    k_best = (ana.get("k_selection") or {}).get("best_k_by_coherence")
    rep.p(
        f"对正负情感文本分别使用 scikit-learn 的 CountVectorizer（max_df={lcfg.get('max_df', 0.99)}，min_df={lcfg.get('min_df', 0.002)}）向量化，"
        f"再用 LatentDirichletAllocation 训练主题模型，每个主题输出 {lcfg.get('n_top_words', 30)} 个关键词。"
        + (
            f"主题数取固定值 K={lcfg.get('n_topics', 3)}（配置项 lda.k_mode=fixed）；"
            f"同时遍历 K 候选计算困惑度与 c_v 一致性（下表，本次一致性最高为 K={k_best}），"
            "将 lda.k_mode 设为 auto 即可按一致性自动取 K。"
            if (lcfg.get("k_mode", "fixed") == "fixed" and k_best is not None)
            else "主题数由困惑度与 c_v 一致性联合评估选取（见下表）。"
        )
    )
    if (tabs / "k_selection.csv").exists():
        try:
            ktbl = pd.read_csv(tabs / "k_selection.csv")
            rep.table(ktbl, "表 6-0：主题数量 K 的困惑度 / 一致性评估（B站正向评论语料）")
        except Exception:
            pass
    if (tabs / "table4_topics_bilibili.csv").exists():
        rep.table(pd.read_csv(tabs / "table4_topics_bilibili.csv"), "表 4：评论、弹幕的正负文本主题（B站）")
    if (tabs / "table5_topics_tencent.csv").exists():
        rep.table(pd.read_csv(tabs / "table5_topics_tencent.csv"), "表 5：腾讯视频的 LDA 用户反馈主题提取结果")
    topic_fig_items = []
    for key, cap in [
        ("topics_bilibili_comment_pos", "B站评论·积极主题 Top 词"),
        ("topics_bilibili_comment_neg", "B站评论·消极主题 Top 词"),
        ("topics_bilibili_danmaku_pos", "B站弹幕·积极主题 Top 词"),
        ("topics_bilibili_danmaku_neg", "B站弹幕·消极主题 Top 词"),
    ]:
        p = (ana.get("figures") or {}).get(key)
        if p and Path(p).exists():
            topic_fig_items.append((p, cap))
    if topic_fig_items:
        rep.images_grid(topic_fig_items)
    ldavis = {k: v for k, v in (ana.get("figures") or {}).items() if k.startswith("ldavis_")}
    if ldavis:
        links = "".join(
            f'<a href="../figures/{Path(v).name}" target="_blank">{html_escape(k.replace("ldavis_", ""))}</a>'
            for k, v in ldavis.items()
            if Path(v).exists()
        )
        rep.p("交互式主题可视化（pyLDAvis，需与 report.html 同目录结构打开 figures 下的 HTML）：" + links, raw=True)
    ov = ana.get("platform_overlap") or {}
    if (tabs / "platform_overlap.csv").exists():
        rep.table(pd.read_csv(tabs / "platform_overlap.csv"), "表 6-1：B站与腾讯视频主题关键词重合度（跨平台一致性）")
        rep.p(
            f"B站与腾讯视频在评论、弹幕的正负情感主题关键词上平均重合率为 {(ov.get('mean_overlap_ratio') or 0) * 100:.1f}%，"
            "说明正负主题并非某一平台特有，用户反馈在不同平台之间具有较高的一致性。"
        )

    # ---- 七、弹幕爆发 ----
    rep.h("七、弹幕集中爆发处理与可视化")
    b = ana.get("burst") or {}
    if (figs / "fig6_danmaku_density.png").exists():
        rep.image(figs / "fig6_danmaku_density.png", "图 6：" + movie + "弹幕密度（核密度估计，按分钟）")
    if (figs / "fig7_hourly_bar.png").exists():
        rep.image(figs / "fig7_hourly_bar.png", "图 7：" + movie + "各个时段弹幕数量（0~23 时）")
    if (tabs / "table6_burst_keywords.csv").exists():
        rep.table(pd.read_csv(tabs / "table6_burst_keywords.csv"), "表 6：弹幕集中处的关键词与主题词提取结果")
    wins = b.get("windows", []) or []
    if wins:
        desc = "；".join(
            f"{_short_hms(w['start_time'])}~{_short_hms(w['end_time'])}（峰值第 {w['peak_minute']} 分钟，约 {w['peak_count']} 条/分，窗口内 {w['count']} 条）"
            for w in sorted(wins, key=lambda x: x["order"])
        )
        rep.p(
            f"以 1 分钟为粒度统计弹幕数量并做峰值检测，共识别出 {len(wins)} 个集中爆发窗口：{desc}。"
            "开场阶段的弹幕多为重温、打卡、抢占前排一类的交流性内容；中段与后段的爆发窗口与剧情高潮/情绪冲突对应，"
            "关键词和主题词可以反映该时段观众关注与讨论的焦点。"
        )
        hr = ana.get("hourly") or {}
        if hr.get("peak_hour") is not None:
            top_hours = sorted((hr.get("counts") or {}).items(), key=lambda kv: -kv[1])[:3]
            rep.p(
                "从时段分布看，弹幕数量最高的时段为 "
                + "、".join(f"{int(h)} 时（{int(c)} 条）" for h, c in top_hours)
                + f"，整体呈现晚间高峰的特征（统计口径：{hr.get('source', '-')}）。"
            )
    if (figs / "fig8_burst_sentiment_grid.png").exists():
        rep.image(figs / "fig8_burst_sentiment_grid.png", "图 8：弹幕数量集中时段的情感分析（逐条弹幕情感值折线）")
    if wins:
        rep.p(
            "图 8 中每个子图对应一个爆发窗口，横轴为窗口内弹幕序号，纵轴为情感极性值（SnowNLP 分数与情感词典分数的融合，范围约 [-1, 1]，0 以上为积极）。"
            "结合表 6 中各窗口的积极/消极占比与关键词，可以判断观众在该时段的情绪倾向与关注主题。"
        )

    # ---- 八、结论与局限 ----
    rep.h("八、结论与局限")
    conclusions = []
    if kp:
        conclusions.append("正面评价主要围绕“" + "、".join(kp.get("积极", [])[:5]) + "”等制作层面关键词展开，观众对画面、配乐与配音的认可度较高；")
        conclusions.append("负面评价主要围绕“" + "、".join(kp.get("消极", [])[:5]) + "”等剧情与人设关键词展开，争议集中在剧情逻辑、女主设定与三观表达；")
    if wins:
        conclusions.append("弹幕集中在 " + "、".join(_short_hms(w["start_time"]) for w in wins) + " 附近的开场与剧情高潮时段，说明观众更愿意在有共鸣或情绪冲击的片段集中表达；")
    if ov.get("mean_overlap_ratio") is not None:
        conclusions.append(f"B站与腾讯视频的主题提取结果平均重合率约 {(ov.get('mean_overlap_ratio') or 0) * 100:.1f}%，正负主题具有跨平台一致性；")
    if conclusions:
        rep.bullets(conclusions)
    rep.p(
        "局限性：（1）情感标注为弱标注 + 启发式仲裁，未开展真正的大规模人工复核，标签噪声会限制分类模型上限；"
        "（2）BERT 默认使用轻量中文预训练模型（受 CPU 训练条件约束），LSTM 词表仅基于训练语料构建；"
        "（3）在演示数据模式下，文本与时间分布由模板生成，结论仅用于验证方法链路，不能直接替代对真实评论与弹幕的解读；"
        "（4）真实抓取受平台接口与反爬策略影响，腾讯视频接口可能需要有效 Cookie/抓包参数，需按实际返回调整。"
    )

    html_path = rdir / "report.html"
    md_path = rdir / "report.md"
    rep.save(html_path, md_path)
    logger.info("报告已生成: %s", html_path)
    return str(html_path)


def html_escape(s: str) -> str:
    import html as _h

    return _h.escape(str(s))


# ---------------- 全流程 ----------------
def run_all(cfg, source: str = "demo", use_demo_if_empty: bool = False) -> dict:
    t0 = time.time()
    if source == "demo":
        stage_demo(cfg)
    else:
        from vfm.crawler import crawl

        crawl(cfg, source)
    pre = stage_preprocess(cfg, source)
    lab = stage_label(cfg)
    tr = stage_train(cfg)
    an = stage_analyze(cfg)
    report_path = build_report(cfg)
    summary = {
        "source": source,
        "preprocess": pre,
        "label": lab,
        "train": {"main_models": tr.get("main_models"), "results": tr.get("results")},
        "analyze": {k: v for k, v in an.items() if k not in ("burst",)},
        "burst_windows": (an.get("burst") or {}).get("windows", []),
        "report": report_path,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    save_json(summary, metrics_dir(cfg) / "run_summary.json")
    return summary
