"""命令行入口：python -m vfm <command>。"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from vfm.config import load_config, output_dir, data_dir


def _setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="vfm", description="视频评论与弹幕的情感分析与主题挖掘（video-feedback-miner）")
    p.add_argument("--config", default=None, help="配置文件路径（默认项目根目录 config.yaml）")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="生成离线示例数据（data/demo）")

    pc = sub.add_parser("crawl", help="抓取真实评论与弹幕（B站/腾讯视频）到 data/raw")
    pc.add_argument("--source", choices=["bilibili", "tencent"], default="bilibili")
    pc.add_argument("--bvid", default=None, help="直接指定 B站 BV 号（跳过搜索）")
    pc.add_argument("--max-videos", type=int, default=None)

    pp = sub.add_parser("preprocess", help="清洗、垃圾过滤、分词")
    pp.add_argument("--source", default="demo")

    pl = sub.add_parser("label", help="双标注器情感标注 + 仲裁")
    pl.add_argument("--annotate", action="store_true", help="在终端中对分歧样本进行人工标注")

    pt = sub.add_parser("train", help="训练 BERT 与 LSTM 并对比")
    pt.add_argument("--models", nargs="+", default=["bert", "lstm"], choices=["bert", "lstm"])

    sub.add_parser("analyze", help="关键词、LDA 主题、弹幕爆发分析与全部图表")
    sub.add_parser("report", help="生成 reports/report.html 与 report.md")

    pr = sub.add_parser("run-all", help="一键运行全流程（demo 数据或先抓取后分析）")
    pr.add_argument("--source", default="demo", help="demo | bilibili | tencent")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _setup_logging(args.verbose)
    cfg = load_config(args.config)

    from vfm import pipeline

    if args.command == "demo":
        paths = pipeline.stage_demo(cfg)
        print("示例数据已生成：")
        for k, v in paths.items():
            print(f"  {k}: {v}")
        return 0

    if args.command == "crawl":
        if getattr(args, "bvid", None):
            cfg["crawler"]["bilibili"]["bvid"] = args.bvid
        if getattr(args, "max_videos", None):
            cfg["crawler"]["max_videos"] = args.max_videos
        from vfm.crawler import crawl

        meta = crawl(cfg, args.source)
        print(f"抓取完成：{meta}")
        return 0

    if args.command == "preprocess":
        stats = pipeline.stage_preprocess(cfg, args.source)
        print(f"预处理完成：原始 {stats['total_input']} → 保留 {stats['total_kept']}（评论 {stats['n_comments']}，弹幕 {stats['n_danmaku']}），垃圾过滤 {stats['total_dropped_garbage']} 条")
        return 0

    if args.command == "label":
        stats = pipeline.stage_label(cfg)
        print(f"情感标注完成：{stats['n']} 条，两标注器一致率 {stats['agree_rate'] * 100:.1f}%，人工标注队列 {stats['queue_size']} 条 → {stats['annotation_queue']}")
        if args.annotate:
            from vfm.labeling import annotate_cli
            from vfm.pipeline import proc_dir

            out = proc_dir(cfg)
            labeled = pipeline._read_csv_opt(out / "labeled.csv")
            if labeled is not None and len(labeled):
                labeled["id"] = labeled.get("id", range(len(labeled)))
                annotated = annotate_cli(labeled)
                annotated.to_csv(out / "labeled.csv", index=False, encoding="utf-8-sig")
                print("人工标注已写回 labeled.csv")
        return 0

    if args.command == "train":
        summary = pipeline.stage_train(cfg, tuple(args.models))
        print(f"训练完成，选用模型：{summary.get('main_models')}")
        print(f"对比表：{summary.get('table1_path')}")
        return 0

    if args.command == "analyze":
        summary = pipeline.stage_analyze(cfg)
        print(f"分析完成，产物目录：{output_dir(cfg)}")
        print(f"图表 {len([k for k in summary.get('figures', {}) if summary['figures'][k]])} 张 / 表格 {len(summary.get('tables', {}))} 个")
        return 0

    if args.command == "report":
        path = pipeline.build_report(cfg)
        print(f"报告已生成：{path}")
        return 0

    if args.command == "run-all":
        summary = pipeline.run_all(cfg, source=args.source)
        print(f"全流程完成（{summary['elapsed_seconds']}s）")
        print(f"  选用模型: {summary['train'].get('main_models')}")
        print(f"  报告: {summary['report']}")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
