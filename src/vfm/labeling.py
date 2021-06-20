"""情感标注：SnowNLP + 百度 AI 开放平台（无密钥时用本地词典兜底）+ 分歧仲裁 + 人工标注队列。"""
from __future__ import annotations

import os
import re
import time
from typing import Iterable

import pandas as pd
import requests

from vfm.preprocess import LABEL_NAMES

LABEL_NEG, LABEL_NEU, LABEL_POS = 0, 1, 2

# ---------------- 本地情感词典（第二标注器兜底 + 仲裁证据） ----------------
POS_WORDS: dict[str, float] = {
    "好看": 1.0, "好听": 1.0, "好美": 1.1, "美": 0.6, "精美": 1.0, "唯美": 1.1, "惊艳": 1.2,
    "感动": 1.1, "泪目": 1.0, "看哭": 1.1, "哭了": 0.7, "心疼": 0.6, "喜欢": 1.0, "喜爱": 1.0,
    "支持": 0.9, "棒": 1.0, "很棒": 1.1, "优秀": 1.0, "精彩": 1.0, "出色": 1.0, "出彩": 1.0,
    "治愈": 0.9, "震撼": 1.0, "细腻": 0.8, "流畅": 0.8, "宏大": 0.8, "良心": 1.0, "期待": 0.7,
    "值得": 0.7, "不错": 0.8, "满分": 1.1, "神作": 1.3, "经典": 0.9, "难得": 0.6, "用心": 0.9,
    "诚意": 0.8, "漂亮": 0.9, "舒服": 0.7, "温暖": 0.8, "温馨": 0.8, "浪漫": 0.7, "可爱": 0.7,
    "好听哭了": 1.2, "绝了": 0.9, "封神": 1.2, "宝藏": 1.0, "入股不亏": 0.9, "喜欢喜欢": 1.0,
    "好看极了": 1.2, "音乐": 0.3, "画面": 0.3, "配音": 0.3, "配乐": 0.3, "国漫": 0.3,
    "大鱼": 0.2, "海棠": 0.2, "爷爷": 0.3, "湫": 0.2, "周深": 0.4, "细节": 0.4, "制作": 0.4,
    "泪崩": 1.1, "破防": 0.9, "绷不住": 0.9, "壁纸": 0.8, "爷青回": 0.9, "绝美": 1.1, "好绝": 1.0,
    "顶": 0.6, "天花板": 1.0, "深入人心": 0.9, "白月光": 1.0, "可爱": 0.7, "好可爱": 0.9,
    "好听哭了": 1.2, "震撼人心": 1.0, "有味道": 0.7, "精彩绝伦": 1.2, "值回票价": 0.9, "入股": 0.7,
}

NEG_WORDS: dict[str, float] = {
    "难看": 1.1, "难听": 1.0, "烂": 1.1, "太烂": 1.2, "差": 0.8, "太差": 1.1, "垃圾": 1.2,
    "无聊": 1.0, "尴尬": 0.9, "狗血": 1.0, "毁三观": 1.2, "三观不正": 1.2, "自私": 1.0,
    "绿茶": 1.1, "玛丽苏": 1.0, "白莲花": 1.0, "卖情怀": 1.1, "圈钱": 1.1, "抄袭": 1.2,
    "失望": 1.0, "劝退": 1.0, "看不懂": 0.8, "拖沓": 0.9, "生硬": 0.8, "烂尾": 1.1,
    "毁": 0.8, "恶心": 1.1, "难受": 0.7, "生气": 0.8, "无语": 0.8, "浪费": 1.0,
    "不值得": 0.9, "崩塌": 0.9, "稀烂": 1.2, "不行": 0.8, "问题": 0.5, "讨厌": 0.9,
    "毁青春": 1.2, "剧情": 0.0, "编剧": 0.2, "导演": 0.2, "烂片": 1.2, "避雷": 1.0,
    "难看死了": 1.3, "什么玩意": 1.1, "莫名其妙": 0.9, "强行": 0.7, "降智": 1.0,
    "不值": 0.9, "救不了": 0.8, "反感": 0.9, "圣母": 0.9, "人设塌": 1.0, "塌了": 0.7,
    "有问题": 0.8, "中评": 0.4, "一般": 0.4, "稀碎": 1.1, "一脸问号": 0.9, "浪费": 1.0,
    "故弄玄虚": 1.0, "中二": 0.6, "神神叨叨": 0.7, "云里雾里": 0.8, "脚趾抠地": 0.9,
    "不至于": 0.2, "犹豫": 0.3, "复杂": 0.1, "偏颇": 0.5, "抬杠": 0.7, "背锅": 0.7,
    "做作": 0.9, "矫情": 0.8, "翻车": 1.0, "空泛": 0.8, "单薄": 0.7, "崩了": 0.8,
}

NEGATIONS = ("不", "没", "无", "别", "未", "非", "莫", "说不上", "谈不上", "算不上")
NEUTRAL_MARKERS = ("中评", "观望", "见仁见智", "两极分化", "不好说", "说不上", "一般般", "打卡", "留名", "路过", "按爪", "占位")
DEGREE_UP = ("非常", "特别", "超级", "极其", "十分", "太", "很", "巨", "超", "最", "好")
DEGREE_DOWN = ("有点", "稍微", "略", "些许", "一点")

_PUNCT_RE = re.compile(r"[\s，。！？!?,.、；;：:…~～\"'“”‘’()（）【】\[\]]+")


def _build_lexicon_tables():
    terms: list[tuple[str, float]] = []
    for w, v in POS_WORDS.items():
        if v:
            terms.append((w, v))
    for w, v in NEG_WORDS.items():
        if v:
            terms.append((w, -v))
    # 长词优先匹配，避免“不好看”里的“好看”抢先命中
    terms.sort(key=lambda x: len(x[0]), reverse=True)
    return terms


_LEX_TERMS = _build_lexicon_tables()


def lexicon_score(text: str) -> float:
    """基于情感词典的极性分数，范围约 [-1, 1]：正>0，负<0。"""
    if not text:
        return 0.0
    s = str(text)
    total = 0.0
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        # 跳过标点/空白
        if ch.isspace() or ch in "，。！？!?,.、；;：:…~～\"'“”‘’()（）【】[]":
            i += 1
            continue
        matched = None
        for term, weight in _LEX_TERMS:
            if s.startswith(term, i):
                matched = (term, weight)
                break
        if matched is None:
            i += 1
            continue
        term, weight = matched
        # 否定词：向前回看 3 个字符（覆盖“说不上/谈不上”等三字否定）
        window = s[max(0, i - 3): i]
        neg = any(ng in window for ng in NEGATIONS)
        deg = 1.0
        for up in DEGREE_UP:
            if window.endswith(up):
                deg = 1.5
                break
        for down in DEGREE_DOWN:
            if window.endswith(down):
                deg = 0.6
                break
        contrib = weight * deg
        if neg:
            contrib = -contrib * 0.8
        total += contrib
        i += len(term)
    if any(mark in s for mark in NEUTRAL_MARKERS):
        total *= 0.35
    return max(-1.0, min(1.0, total / (abs(total) + 1.0) * 1.0)) if total else 0.0


def lexicon_label(text: str, margin: float = 0.15) -> int:
    sc = lexicon_score(text)
    if sc > margin:
        return LABEL_POS
    if sc < -margin:
        return LABEL_NEG
    return LABEL_NEU


# ---------------- SnowNLP ----------------
def snownlp_score(text: str) -> float:
    """SnowNLP 情感概率：越接近 1 越积极。"""
    try:
        from snownlp import SnowNLP
    except Exception:  # pragma: no cover - 依赖缺失时的兜底
        return 0.5 + 0.5 * lexicon_score(str(text or ""))
    if not text or not str(text).strip():
        return 0.5
    try:
        score = float(SnowNLP(str(text)).sentiments)
    except Exception:
        score = float("nan")
    if score != score:  # NaN
        return 0.5
    return max(0.0, min(1.0, score))


def snow_label_from_score(score: float, pos_thr: float = 0.6, neg_thr: float = 0.4) -> int:
    try:
        s = float(score)
    except (TypeError, ValueError):
        return LABEL_NEU
    if s != s:  # NaN
        return LABEL_NEU
    if s >= pos_thr:
        return LABEL_POS
    if s < neg_thr:
        return LABEL_NEG
    return LABEL_NEU


# ---------------- 百度 AI 开放平台 NLP ----------------
class BaiduSentimentClient:
    """百度 AI 开放平台情感倾向分析接口客户端（access_token 自动缓存刷新）。"""

    TOKEN_URL = "https://aip.baidubce.com/oauth/2.2.0/token"
    API_URL = "https://aip.baidubce.com/rpc/2.0/nlp/v1/sentiment_classify"

    def __init__(self, api_key: str, secret_key: str, timeout: int = 10):
        self.api_key = api_key
        self.secret_key = secret_key
        self.timeout = timeout
        self._token: str | None = None
        self._expire_at: float = 0.0

    def _get_token(self) -> str:
        if self._token and time.time() < self._expire_at - 60:
            return self._token
        resp = requests.post(
            self.TOKEN_URL,
            params={
                "grant_type": "client_credentials",
                "client_id": self.api_key,
                "client_secret": self.secret_key,
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        if "access_token" not in data:
            raise RuntimeError(f"百度 token 获取失败: {data}")
        self._token = data["access_token"]
        self._expire_at = time.time() + float(data.get("expires_in", 2592000))
        return self._token

    def classify(self, text: str) -> tuple[int, float]:
        """返回 (label 0/1/2, confidence)。百度返回 sentiment: 0负向 1中性 2正向，confidence 0~1。"""
        token = self._get_token()
        resp = requests.post(
            self.API_URL,
            params={"access_token": token},
            json={"text": str(text)[:2000]},
            headers={"Content-Type": "application/json"},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        if "items" in data and data["items"]:
            item = data["items"][0]
            return int(item.get("sentiment", 1)), float(item.get("confidence", 0.5))
        # 兼容旧版响应字段
        if "sentiment" in data:
            return int(data["sentiment"]), float(data.get("confidence", 0.5))
        raise RuntimeError(f"百度情感接口返回异常: {data}")


class SecondLabeler:
    """第二标注器：有百度密钥走百度 API，否则用本地词典。"""

    def __init__(self, api_key: str = "", secret_key: str = "", timeout: int = 10):
        self.provider = "lexicon"
        self.client: BaiduSentimentClient | None = None
        if api_key and secret_key:
            self.client = BaiduSentimentClient(api_key, secret_key, timeout=timeout)
            self.provider = "baidu"

    def label(self, text: str) -> tuple[int, float]:
        if self.client is not None:
            try:
                return self.client.classify(text)
            except Exception:
                self.provider = "lexicon_fallback"
                self.client = None
        sc = lexicon_score(text)
        lab = LABEL_POS if sc > 0.15 else (LABEL_NEG if sc < -0.15 else LABEL_NEU)
        return lab, min(1.0, abs(sc) + 0.15)


# ---------------- 仲裁 ----------------
def adjudicate(
    text: str,
    snow_score: float,
    second_label: int,
    second_conf: float,
    neutral_margin: float = 0.15,
    mode: str = "heuristic",
) -> tuple[int, str]:
    """对两个标注器不一致的样本做仲裁。返回 (最终标签, 来源)。

    mode='heuristic'：综合 SnowNLP 分数、第二标注器置信度、本地词典分数加权；
    mode='manual'：不自动裁决，交由人工标注队列（此处暂记为中立并标记 pending_manual）。
    """
    snow_lab = snow_label_from_score(snow_score)
    if snow_lab == int(second_label):
        return snow_lab, "agree"
    if mode == "manual":
        return LABEL_NEU, "pending_manual"

    s = max(-1.0, min(1.0, (float(snow_score) - 0.5) * 2.0))
    b_sign = {LABEL_NEG: -1.0, LABEL_NEU: 0.0, LABEL_POS: 1.0}[int(second_label)]
    b = b_sign * max(0.0, min(1.0, float(second_conf)))
    lex = lexicon_score(text)
    # 领域词典在影视评论上比通用 SnowNLP 更稳，权重略高
    total = 0.20 * s + 0.20 * b + 0.60 * lex
    if total > neutral_margin:
        return LABEL_POS, "heuristic"
    if total < -neutral_margin:
        return LABEL_NEG, "heuristic"
    return LABEL_NEU, "heuristic"


_LABEL_TEXT_MAP = {
    "负面": LABEL_NEG, "消极": LABEL_NEG, "负向": LABEL_NEG, "差评": LABEL_NEG, "neg": LABEL_NEG, "negative": LABEL_NEG,
    "中立": LABEL_NEU, "中性": LABEL_NEU, "一般": LABEL_NEU, "neu": LABEL_NEU, "neutral": LABEL_NEU,
    "正面": LABEL_POS, "积极": LABEL_POS, "正向": LABEL_POS, "好评": LABEL_POS, "pos": LABEL_POS, "positive": LABEL_POS,
}


def parse_label(value) -> int:
    """把人工标注的各种写法归一为 0/1/2。"""
    if value is None:
        raise ValueError("空标签")
    if isinstance(value, (int, float)):
        if value != value:
            raise ValueError("空标签")
        iv = int(value)
        if iv in (0, 1, 2) and float(value) == iv:
            return iv
        raise ValueError(f"非法标签: {value!r}")
    s = str(value).strip().lower()
    if s in ("0", "1", "2"):
        return int(s)
    if s in _LABEL_TEXT_MAP:
        return _LABEL_TEXT_MAP[s]
    raise ValueError(f"无法识别的标签: {value!r}")


def _resolve_second_labeler(sentiment_cfg: dict | None) -> SecondLabeler:
    cfg = sentiment_cfg or {}
    key = cfg.get("baidu_api_key") or os.environ.get("BAIDU_AI_API_KEY", "")
    secret = cfg.get("baidu_secret_key") or os.environ.get("BAIDU_AI_SECRET_KEY", "")
    return SecondLabeler(key, secret)


def label_frame(df: pd.DataFrame, sentiment_cfg: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """对文本列执行双标注 + 仲裁，输出带最终 label 的 DataFrame 及统计。"""
    cfg = sentiment_cfg or {}
    pos_thr = float(cfg.get("snow_pos_threshold", 0.6))
    neg_thr = float(cfg.get("snow_neg_threshold", 0.4))
    margin = float(cfg.get("neutral_margin", 0.15))
    mode = cfg.get("adjudication", "heuristic")

    out = df.copy().reset_index(drop=True)
    if "id" not in out.columns:
        out["id"] = range(len(out))
    text_col = "clean_text" if "clean_text" in out.columns else "text"

    second = _resolve_second_labeler(cfg)
    snow_scores: list[float] = []
    snow_labels: list[int] = []
    second_labels: list[int] = []
    second_confs: list[float] = []
    labels: list[int] = []
    sources: list[str] = []

    for text in out[text_col].fillna("").astype(str).tolist():
        sc = snownlp_score(text)
        sl = snow_label_from_score(sc, pos_thr, neg_thr)
        bl, bc = second.label(text)
        final, src = adjudicate(text, sc, bl, bc, neutral_margin=margin, mode=mode)
        snow_scores.append(round(sc, 6))
        snow_labels.append(sl)
        second_labels.append(bl)
        second_confs.append(round(float(bc), 4))
        labels.append(final)
        sources.append(src)

    out["snow_score"] = snow_scores
    out["snow_label"] = snow_labels
    out["second_label"] = second_labels
    out["second_conf"] = second_confs
    out["second_provider"] = second.provider
    out["label"] = labels
    out["label_source"] = sources
    out["label_name"] = out["label"].map(LABEL_NAMES)
    # 连续极性分（用于图 8 情感折线）：SnowNLP 与词典的平均
    out["polarity"] = [
        round(0.5 * ((sc - 0.5) * 2.0) + 0.5 * lexicon_score(t), 4)
        for sc, t in zip(snow_scores, out[text_col].fillna("").astype(str).tolist())
    ]

    n = len(out)
    agree = int((out["label_source"] == "agree").sum())
    dist = out["label"].value_counts().reindex([0, 1, 2], fill_value=0).to_dict()
    stats = {
        "n": n,
        "agree": agree,
        "agree_rate": round(agree / n, 4) if n else 0.0,
        "disagree": n - agree,
        "second_provider": second.provider,
        "label_distribution": {LABEL_NAMES[k]: int(v) for k, v in dist.items()},
        "label_distribution_ratio": {LABEL_NAMES[k]: round(v / n, 4) if n else 0.0 for k, v in dist.items()},
    }
    return out, stats


def export_annotation_queue(df: pd.DataFrame, path) -> pd.DataFrame:
    """导出两标注器不一致的样本，供人工标注（human_label 列留空）。"""
    disagree = df[df["label_source"] != "agree"].copy()
    cols = [c for c in ["id", "platform", "type", "text", "clean_text", "snow_score", "snow_label", "second_label", "second_conf", "label"] if c in disagree.columns]
    queue = disagree[cols].copy()
    queue["human_label"] = ""
    queue.to_csv(path, index=False, encoding="utf-8-sig")
    return queue


def apply_manual_annotations(df: pd.DataFrame, annotated_path) -> pd.DataFrame:
    """读取填好 human_label 的标注文件并回填最终标签。"""
    ann = pd.read_csv(annotated_path)
    if "id" not in ann.columns or "human_label" not in ann.columns:
        raise ValueError("标注文件必须包含 id 与 human_label 两列")
    out = df.copy()
    ann = ann[ann["human_label"].notna() & (ann["human_label"].astype(str).str.strip() != "")]
    for _, row in ann.iterrows():
        lab = parse_label(row["human_label"])
        idx = out.index[out["id"] == row["id"]]
        if len(idx) == 0:
            continue
        out.loc[idx, "label"] = lab
        out.loc[idx, "label_source"] = "manual"
    out["label_name"] = out["label"].map(LABEL_NAMES)
    return out


def annotate_cli(df: pd.DataFrame, input_fn=input) -> pd.DataFrame:
    """终端交互式人工标注（逐条显示文本与两个标注器结果，输入 0/1/2 回填）。"""
    out = df.copy()
    todo = out[out["label_source"] != "agree"]
    text_col = "clean_text" if "clean_text" in out.columns else "text"
    for idx, row in todo.iterrows():
        prompt = (
            f"\n[{row.get('id')}] {row[text_col]}\n"
            f"  SnowNLP={row['snow_label']} 第二标注={row['second_label']} 当前={row['label']} "
            f"→ 输入 0/1/2 (回车跳过): "
        )
        ans = str(input_fn(prompt)).strip()
        if ans in ("0", "1", "2"):
            out.at[idx, "label"] = int(ans)
            out.at[idx, "label_source"] = "manual"
    out["label_name"] = out["label"].map(LABEL_NAMES)
    return out
