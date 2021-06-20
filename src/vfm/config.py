"""配置加载：默认值 + config.yaml 深度合并，路径解析。"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

DEFAULTS: dict = {
    "target_movie": "大鱼海棠",
    "paths": {"data_dir": "data", "output_dir": "outputs"},
    "crawler": {
        "source": "demo",
        "keyword": "大鱼海棠",
        "max_videos": 3,
        "max_comment_pages": 15,
        "max_danmaku_videos": 3,
        "delay_seconds": 0.5,
        "timeout": 15,
        "bilibili": {"bvid": "", "cookie": ""},
        "tencent": {"vid": "", "comment_id": ""},
    },
    "preprocess": {
        "min_unique_ratio": 0.5,
        "min_length": 1,
        "dedupe": False,
        "user_dict": [],
    },
    "sentiment": {
        "snow_pos_threshold": 0.6,
        "snow_neg_threshold": 0.4,
        "baidu_api_key": "",
        "baidu_secret_key": "",
        "adjudication": "heuristic",
        "neutral_margin": 0.15,
    },
    "models": {
        "seed": 42,
        "test_size": 0.2,
        "val_size": 0.1,
        "main_model": "auto",
        "bert": {
            "name": "uer/chinese_roberta_L-2_H-128",
            "mirror": "https://hf-mirror.com",
            "pretrained": True,
            "max_len": 64,
            "batch_size": 16,
            "epochs": 2,
            "lr": 1e-4,
            "weight_decay": 0.01,
            "max_samples": 0,
        },
        "lstm": {
            "emb_dim": 128,
            "hidden_dim": 128,
            "num_layers": 2,
            "dropout": 0.3,
            "batch_size": 32,
            "epochs": 6,
            "lr": 1e-3,
            "max_len": 96,
            "min_freq": 1,
            "max_vocab": 20000,
        },
        "predict_batch_size": 64,
    },
    "keywords": {"topn": 20, "method": "tfidf", "wordcloud_topn": 120},
    "lda": {
        "n_topics": 3,
        "k_mode": "fixed",
        "k_candidates": [2, 3, 4, 5],
        "max_df": 0.99,
        "min_df": 0.002,
        "n_top_words": 30,
        "max_iter": 30,
        "learning_method": "batch",
        "random_state": 42,
        "compute_k_selection": True,
    },
    "burst": {
        "window_minutes": 2,
        "top_k": 3,
        "min_gap_minutes": 10,
        "min_danmaku_per_minute": 3,
        "top_keywords": 12,
        "n_topic_words": 10,
        "sentiment_line_max_points": 120,
    },
    "report": {
        "title": "视频评论和弹幕的用户的情感分析和主题挖掘",
        "subtitle": "基于《大鱼海棠》B站与腾讯视频评论及弹幕的实证分析",
    },
}


def deep_merge(base: dict, override: dict) -> dict:
    """递归合并字典，override 优先，返回新对象。"""
    out = copy.deepcopy(base)
    for key, val in (override or {}).items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def _guess_root(config_path: Path | None) -> Path:
    if config_path is not None:
        return config_path.resolve().parent
    cwd = Path.cwd()
    if (cwd / "config.yaml").exists():
        return cwd
    return Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None, root: str | Path | None = None) -> dict:
    """读取配置文件并与默认配置合并；结果中 `_root` 为项目根目录字符串。"""
    config_path: Path | None
    if path is None:
        default_path = _guess_root(None) / "config.yaml"
        config_path = default_path if default_path.exists() else None
    else:
        config_path = Path(path)
        if not config_path.exists():
            raise FileNotFoundError(f"配置文件不存在: {config_path}")

    user_cfg: dict = {}
    if config_path is not None:
        with open(config_path, "r", encoding="utf-8") as fh:
            user_cfg = yaml.safe_load(fh) or {}
        if not isinstance(user_cfg, dict):
            raise ValueError("config.yaml 顶层必须是映射（字典）")

    cfg = deep_merge(DEFAULTS, user_cfg)
    cfg["_root"] = str(Path(root).resolve() if root is not None else _guess_root(config_path))
    return cfg


def project_root(cfg: dict) -> Path:
    return Path(cfg.get("_root") or Path.cwd())


def data_dir(cfg: dict) -> Path:
    return project_root(cfg) / cfg["paths"]["data_dir"]


def output_dir(cfg: dict) -> Path:
    return project_root(cfg) / cfg["paths"]["output_dir"]


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
