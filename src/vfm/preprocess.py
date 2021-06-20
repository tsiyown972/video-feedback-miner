"""文本预处理：清洗、垃圾过滤、jieba 分词、停用词与自定义词库。"""
from __future__ import annotations

import logging
import re
from typing import Iterable

import jieba
import pandas as pd

jieba.setLogLevel(logging.ERROR)

LABEL_NAMES = {0: "消极", 1: "中立", 2: "积极"}

LABEL_ORDER = [0, 1, 2]

# 内置中文停用词（评论/弹幕常见虚词与语气词）
DEFAULT_STOPWORDS: set[str] = {
    "的", "了", "是", "我", "你", "他", "她", "它", "们", "这", "那", "就", "都", "也", "在",
    "有", "和", "与", "及", "或", "而", "但", "却", "还", "又", "再", "很", "太", "更", "最",
    "吗", "呢", "吧", "啊", "呀", "哦", "嗯", "哈", "啦", "嘛", "么", "哟", "呗", "咯", "呐",
    "一个", "一部", "一片", "一种", "这个", "那个", "这些", "那些", "这里", "那里", "这样", "那样",
    "什么", "怎么", "为什么", "哪里", "哪个", "谁", "多少", "几", "一下", "一点", "一些", "一直",
    "就是", "还是", "不是", "没有", "可以", "可能", "应该", "已经", "因为", "所以", "但是", "不过",
    "而且", "然后", "如果", "虽然", "即使", "只是", "只有", "还有", "以为", "觉得", "感觉", "认为",
    "自己", "我们", "你们", "他们", "她们", "它们", "大家", "别人", "人家", "时候", "现在", "当时",
    "非常", "真的", "比较", "有点", "有些", "确实", "实在", "特别", "十分", "极其", "完全", "简直",
    "于是", "接着", "于是乎", "同时", "另外", "此外", "总之", "反正", "毕竟", "到底", "究竟",
    "这部", "那部", "这场", "这样的", "那种", "这种", "一样", "一般", "其实", "本来", "原来",
    "哈哈", "哈哈哈", "哈哈哈哈", "嘻嘻", "嘿嘿", "呜呜", "呵呵", "嗯嗯", "哦哦",
    "说", "看", "做", "去", "来", "上", "下", "中", "里", "到", "把", "被", "给", "让", "对",
    "跟", "比", "向", "从", "以", "为", "于", "之", "其", "所", "等", "等等", "之类的",
    "吧", "哇", "诶", "欸", "唉", "哎呀", "哎", "噢", "喔", "嗯呐", "吗嘛",
    "次刷", "一段", "吵得", "好凶", "太快", "一次",
}

DEFAULT_USER_DICT = [
    "大鱼海棠", "椿", "湫", "鲲", "灵婆", "鼠婆", "周深", "国漫", "国产动漫",
    "绿茶", "三观", "画风", "配乐", "配音", "台词", "湫椿", "椿湫", "导演", "编剧", "烂尾",
    "泪目", "高能", "名场面",
]

_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_AT_RE = re.compile(r"@[\w\-\u4e00-\u9fff]+")
_BRACKET_EMOJI_RE = re.compile(r"\[[^\[\]]{1,8}\]")
_HTML_RE = re.compile(r"<[^>]+>")
_TOPIC_RE = re.compile(r"#([^#]{1,40})#")
_WS_RE = re.compile(r"\s+")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f\u200b-\u200f\ufeff]")
_TOKEN_RE = re.compile(r"^[\w\u4e00-\u9fff]+$")
_DIGIT_RE = re.compile(r"^\d+$")


def clean_text(text) -> str:
    """清洗单条文本：去 URL、@、表情标签、HTML、控制符，压缩空白。"""
    if text is None:
        return ""
    if not isinstance(text, str):
        if text != text:  # NaN
            return ""
        text = str(text)
    s = _CTRL_RE.sub("", text)
    s = _URL_RE.sub(" ", s)
    s = _AT_RE.sub(" ", s)
    s = _HTML_RE.sub(" ", s)
    s = _BRACKET_EMOJI_RE.sub(" ", s)
    s = _TOPIC_RE.sub(r"\1", s)
    s = _WS_RE.sub(" ", s)
    return s.strip()


def is_informative(text: str, min_unique_ratio: float = 0.5) -> bool:
    """垃圾文本过滤规则：保留 len(set(s))/len(s) > min_unique_ratio 的文本。"""
    if not text:
        return False
    compact = "".join(text.split())
    if not compact:
        return False
    return (len(set(compact)) / len(compact)) > min_unique_ratio


def time_sec_to_hms(seconds: float) -> str:
    """播放时间戳（秒）转 HH:MM:SS。"""
    try:
        total = int(float(seconds))
    except (TypeError, ValueError):
        return ""
    if total < 0:
        total = 0
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


class ChineseTokenizer:
    """jieba 分词器：加载自定义词库 + 停用词过滤。"""

    def __init__(
        self,
        user_dict: Iterable[str] | None = None,
        stopwords: Iterable[str] | None = None,
        min_token_len: int = 2,
        keep_single_in_dict: bool = True,
    ):
        self.user_words = set(user_dict) if user_dict is not None else set(DEFAULT_USER_DICT)
        for word in self.user_words:
            if word:
                jieba.add_word(str(word))
        self.stopwords = set(DEFAULT_STOPWORDS) if stopwords is None else set(stopwords)
        if stopwords is not None:
            self.stopwords |= set(DEFAULT_STOPWORDS)
        self.min_token_len = min_token_len
        self.keep_single_in_dict = keep_single_in_dict

    def cut(self, text: str) -> list[str]:
        if not text:
            return []
        out: list[str] = []
        for w in jieba.lcut(text):
            w = w.strip()
            if not w or w in self.stopwords:
                continue
            if not _TOKEN_RE.match(w) or _DIGIT_RE.match(w):
                continue
            if len(w) < self.min_token_len:
                if not (self.keep_single_in_dict and w in self.user_words):
                    continue
            out.append(w)
        return out

    def segment(self, text: str) -> str:
        return " ".join(self.cut(text))


def make_tokenizer(preprocess_cfg: dict | None = None) -> ChineseTokenizer:
    cfg = preprocess_cfg or {}
    return ChineseTokenizer(user_dict=cfg.get("user_dict") or DEFAULT_USER_DICT)


def add_time_str(df: pd.DataFrame) -> pd.DataFrame:
    """为弹幕补充 time_str（秒 → HH:MM:SS）；若已有则保留。"""
    df = df.copy()
    if "time_str" not in df.columns or df["time_str"].isna().all():
        if "time_sec" in df.columns:
            df["time_str"] = df["time_sec"].map(time_sec_to_hms)
    return df


def preprocess_frame(
    df: pd.DataFrame,
    tokenizer: ChineseTokenizer | None = None,
    text_col: str = "text",
    min_unique_ratio: float = 0.5,
    min_length: int = 1,
    dedupe: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """清洗 + 过滤垃圾文本 + 分词。返回 (处理后的 DataFrame, 统计信息)。"""
    df = df.copy()
    n_input = len(df)
    if text_col not in df.columns:
        raise KeyError(f"缺少文本列: {text_col}")

    raw = df[text_col].fillna("").astype(str)
    df["clean_text"] = raw.map(clean_text)

    nonempty = df["clean_text"].str.len() >= int(min_length)
    informative = df["clean_text"].map(lambda s: is_informative(s, min_unique_ratio))
    dropped_empty = int((~nonempty).sum())
    dropped_garbage = int((nonempty & ~informative).sum())
    df = df[nonempty & informative].copy()

    if dedupe:
        df = df.drop_duplicates(subset=["clean_text"]).copy()

    if tokenizer is None:
        tokenizer = ChineseTokenizer()
    df["tokens"] = df["clean_text"].map(tokenizer.cut)
    df["tokens_str"] = df["tokens"].map(" ".join)
    df = df[df["tokens_str"].str.len() > 0].reset_index(drop=True)
    df = add_time_str(df)

    stats = {
        "input": n_input,
        "dropped_empty": dropped_empty,
        "dropped_garbage": dropped_garbage,
        "kept": int(len(df)),
    }
    return df, stats
