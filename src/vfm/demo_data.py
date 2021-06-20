"""离线演示数据生成：模拟《大鱼海棠》B站/腾讯视频评论与弹幕的文本、时间与情感分布。

设计目标：
- 文本按常见评论主题构造（正面：画面/音乐/配音/国漫/感动；负面：剧情/女主/三观/编剧/台词），
  并混入 Neutral 与重复噪声（用于验证 len(set)/len > 0.5 的垃圾过滤规则）。
- 弹幕时间戳呈三峰分布（开场约 2 分钟、约 40 分钟、约 86 分钟），便于检验弹幕集中爆发分析。
- 评论/弹幕的发布小时服从晚间高峰分布（对应图 7 的“各个时段弹幕数量”）。
- 生成的数据带 gt_label 列（仅 demo 有），供测试与标注质量检查使用，流水线不会读取它。
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

DURATION_MIN = 150.0  # 电影时长（分钟）
START_DATE = dt.date(2016, 7, 8)
END_DATE = dt.date(2021, 6, 30)

HOUR_WEIGHTS = np.array(
    [50, 30, 18, 10, 6, 4, 5, 6, 8, 20, 28, 35, 48, 46, 52, 53, 54, 52, 68, 86, 80, 75, 70, 60],
    dtype=float,
)
HOUR_WEIGHTS = HOUR_WEIGHTS / HOUR_WEIGHTS.sum()

# ---------------- 文本模板 ----------------
COMMENT_PREFIX = ["", "说实话，", "讲真，", "刚看完，", "二刷之后觉得，", "必须说，", "看完想说，", "真心觉得，"]
COMMENT_SUFFIX = ["", "。", "！", "，推荐大家去看。", "，期待第二部。", "，希望国漫越来越好。", "，值回票价。"]

POS_COMMENT_CORES = [
    "画面真的太美了，每一帧都能当壁纸，国风韵味十足",
    "画风惊艳到我了，水墨质感配上福建土楼，非常有中国味道",
    "配乐加分，周深唱的那首歌听一次哭一次，声音太干净了",
    "配音很用心，爷爷的声音一出来我就绷不住了",
    "大鱼和爷爷的设定太温柔了，看得人心疼",
    "国产动漫能做到这种完成度真的很不容易，支持国漫",
    "音乐和画面配合得特别好，坐在电影院里很沉浸",
    "故事里的东方浪漫很打动人，细节做得很用心",
    "湫对椿的感情太让人感动了，看完久久缓不过来",
    "画面宏大又细腻，制作水平在当年绝对是顶尖的",
    "很喜欢这种国风美术风格，配色舒服，音乐也好听",
    "虽然评价两极，但我真的很吃这一套，感动到了",
    "周深的歌声一响起来鸡皮疙瘩都起来了，太好听了",
    "爷爷变成海棠树那段直接看哭，配音和配乐都很到位",
    "作为国漫支持者，大鱼的画面和配乐值得满分",
    "画面美到失语，音乐也好听得过分，值得二刷",
    "制作细节很考究，从建筑到服饰都透着国风美感",
    "期待第二部，国产动画需要更多这样的尝试",
    "看完最大的感受是惊艳，画风太独特了，台词也很有味道",
    "阿姨带着孩子去看的，出来一直在说画面好看音乐好听",
    "海棠花的意象贯穿全片，画面真的很唯美，深受感动",
    "很喜欢湫这个角色，配音加分，心疼这孩子",
    "支持大鱼海棠，画面和音乐是拿得出手的国漫名片",
    "第一次在影院看到这么美的国风动画，画面配乐都在线",
    "看的是情怀也是用心，大鱼和爷爷让我觉得很温暖",
    "配乐真是灵魂，每一段都恰到好处，画面也很精致",
    "不管是画风还是配乐都能感受到制作组的诚意，推荐",
    "哪怕有缺点，这画面这音乐也足够我喜欢很多年了",
    "重温依然会被画面和音乐打动，国漫值得支持",
    "影片的画面表现力太强了，配乐也很有记忆点，喜欢",
]

NEG_COMMENT_CORES = [
    "剧情太乱了，讲到最后完全看不懂想表达什么",
    "女主太自私了，为了一个人把全村都搭进去，真的绿茶",
    "三观真的有问题，把自我感动当成爱情来歌颂",
    "编剧和导演要负主要责任，故事根本没讲明白",
    "台词太尴尬了，动不动就强行煽情，看得脚趾抠地",
    "画面是好看，但故事空洞，卖情怀圈钱罢了",
    "浪费了这么好的美术，剧情烂尾，非常失望",
    "女主的人设塌了，动不动就哭，遇到事一点担当都没有",
    "国产动画的通病又犯了，重画面轻剧情，圈钱套路",
    "看完只觉得莫名其妙，三观不正，不值得票价",
    "导演想表达的东西太多，结果什么都没讲清楚",
    "灵婆的设定神神叨叨，台词晦涩，看得云里雾里",
    "故事节奏拖沓，人物动机生硬，编剧该反思",
    "说是国漫之光，结果剧情狗血，被宣传骗进电影院的",
    "大鱼海棠最大的问题就是剧本，三观和逻辑都站不住",
    "画面再美也救不了稀烂的剧情，看得很无语",
    "女主的所作所为让人反感，自私又圣母，实在喜欢不起来",
    "台词特别生硬，很多对白像在念课文，尴尬",
    "故弄玄虚的故事，看不懂，也不觉得好看",
    "卖情怀卖得很刻意，情节发展毫无逻辑，失望",
    "编剧把爱情写得莫名其妙，湫的付出更是被当成理所当然",
    "宣传吹得太过了，除了画面一无是处，不建议去看",
    "整部电影就像一场自我感动的梦，醒来只觉得不值",
    "期望越大失望越大，剧情和人物塑造都太单薄",
    "三观炸裂，女主的行为根本没法认同，避雷",
    "故事讲不利索，台词又中二，实在没法入戏",
    "导演和编剧浪费了这么好的画面，可惜",
    "看到一半就想离场，剧情拖沓，逻辑混乱",
    "圈钱的烂片，除了美术一无所有，很失望",
    "口碑两极不是没有原因的，剧本问题太大了",
]

NEU_COMMENT_CORES = [
    "还没看，先来评论区观望一下",
    "刚看完，心情有点复杂，不知道该怎么评价",
    "画面和音乐确实不错，但故事见仁见智吧",
    "有人能解释一下结尾的意思吗",
    "第一次看这种画风的国漫，感觉挺新鲜的",
    "在电影院看的，中途去了一趟洗手间",
    "朋友强烈推荐才来看的，先占个位置",
    "不太懂这个题材，但美术确实有特色",
    "看完出来大家都在讨论，评价好像不太一样",
    "陪我妹妹看的，她很喜欢，我个人一般",
    "几年前看过一次，今天陪室友重温",
    "这电影的评价好像一直很两极分化",
    "打卡一下，之后有空写写感受",
    "预告片剪得不错，正片还在犹豫要不要看",
    "看完没太大感觉，也说不上讨厌",
    "评论区吵得好热闹，先看看情况",
    "电影院排片不多了，好不容易买到票",
    "怎么说呢，有喜欢的点也有劝退的点",
    "先打四星观望，等二刷再改",
    "我可能是来看周深和配乐的",
    "画面不错，剧情一般，综合一下给个中评",
    "刚看完，说不上好看也说不上难看",
]

DANMAKU_POS = [
    "画面太美了", "这画风绝了", "周深的声音太好听了", "看哭了呜呜呜", "国漫崛起",
    "爷爷走好", "大鱼海棠yyds", "配乐封神", "每一帧都是壁纸", "二刷还是很感动",
    "awsl 太美了", "这配色好舒服", "音乐一响就泪目", "细节满分", "国风太顶了",
    "支持国漫", "大鱼好可爱", "配音好用心", "制作用心了", "名场面预警",
    "这画面我能吹一辈子", "呜呜呜太好看了", "泪目了家人们", "周深一开口就破防", "宝藏电影",
]
DANMAKU_NEG = [
    "剧情什么玩意", "女主太自私了", "三观不正", "编剧出来挨打", "看不懂",
    "卖情怀罢了", "台词好尴尬", "可惜了这画面", "烂尾了属于是", "女主绿茶实锤",
    "什么莫名其妙的剧情", "导演你管这叫故事", "圈钱", "避雷", "看得我一脸问号",
    "人设崩了", "强行煽情", "脚趾抠地", "浪费我的票钱", "不建议看",
]
DANMAKU_NEU = [
    "打卡", "前排", "第一次看", "重温", "有人吗", "火钳刘明", "考古",
    "留个脚印", "路过", "名场面来了", "前方高能", "第一次看，先留个名",
    "来了来了", "这弹幕怎么这么多", "按个爪",
]
DANMAKU_OPENING = [
    "来重温了", "第一次看，留个脚印", "打卡", "2021年还有人看吗", "爷青回",
    "又回来看一遍", "听说很虐先做个心理准备", "前排合影", "火钳刘明",
    "大家好啊", "开头这画面就震惊了", "来考古了", "重温经典", "第N次刷了",
    "终于有空看了", "这BGM一响就回来了", "先打卡再说", "看到弹幕这么多就知道不简单",
]
DANMAKU_CLIMAX1 = [
    "泪目了", "这段太感人了", "爷爷别走", "呜呜呜呜", "配乐杀我",
    "看哭了家人们", "这幕好美", "名场面", "心里好难受", "爷爷真的太好了",
    "破防了", "画面封神", "这里真的绷不住", "OST也太好听了", "心疼爷爷",
    "大鱼长大了", "眼泪止不住了", "这段音乐永远的神", "太温柔了吧", "这个画面绝了",
]
DANMAKU_CLIMAX2 = [
    "湫也太惨了", "女主真的自私", "这里三观不对吧", "泪崩", "心疼湫",
    "为什么要这样对湫", "不能接受这个结局", "编剧你没有心", "这里太虐了", "呜呜呜湫",
    "这剧情我不能理解", "看一次难受一次", "海棠花开了", "湫化作人间风雨", "意难平",
    "女主你到底在干嘛", "这一段吵得好凶", "结局太快了", "舍不得结束", "破防了真的",
]
GARBAGE_TEXTS = [
    "哈哈哈哈哈哈哈哈哈哈哈哈", "好看好看好看好看好看", "啊啊啊啊啊啊啊啊啊啊啊啊",
    "11111111111111111111", "66666666666666666666", "awslawslawslawslawsl",
    "好好好好好好好好好好好好", "顶顶顶顶顶顶顶顶顶顶顶顶", "哭哭哭哭哭哭哭哭哭哭哭哭",
    "哈哈哈哈哈哈哈哈", "来了来了来了来了来了来了", "！！！？？？！！！？？？",
]


def _pick(rng: np.random.Generator, seq: list[str]) -> str:
    return seq[int(rng.integers(0, len(seq)))]


def _compose_comment(rng: np.random.Generator, label: int, platform: str) -> str:
    if label == 2:
        core = _pick(rng, POS_COMMENT_CORES)
        prefix = _pick(rng, COMMENT_PREFIX) if rng.random() < 0.5 else ""
        suffix = _pick(rng, COMMENT_SUFFIX) if rng.random() < 0.5 else ""
        text = prefix + core + suffix
        if platform == "bilibili" and rng.random() < 0.18:
            text += " " + _pick(rng, ["yyds", "awsl", "泪目", "doge", "破防了"])
        return text
    if label == 0:
        core = _pick(rng, NEG_COMMENT_CORES)
        prefix = _pick(rng, COMMENT_PREFIX) if rng.random() < 0.4 else ""
        suffix = _pick(rng, COMMENT_SUFFIX) if rng.random() < 0.35 else ""
        if prefix.endswith("，") is False and prefix:
            prefix += "，"
        return prefix + core + suffix
    core = _pick(rng, NEU_COMMENT_CORES)
    if rng.random() < 0.3:
        core += _pick(rng, ["。", "？", "……", "，蹲一个解释"])
    return core


def _sample_hour(rng: np.random.Generator) -> int:
    return int(rng.choice(24, p=HOUR_WEIGHTS))


def _sample_comment_time(rng: np.random.Generator) -> tuple[pd.Timestamp, int]:
    days = (END_DATE - START_DATE).days
    d = START_DATE + dt.timedelta(days=int(rng.integers(0, days + 1)))
    h = _sample_hour(rng)
    m = int(rng.integers(0, 60))
    s = int(rng.integers(0, 60))
    ts = pd.Timestamp(dt.datetime(d.year, d.month, d.day, h, m, s))
    return ts, h


def _sample_danmaku_time(rng: np.random.Generator) -> float:
    """三峰 + 均匀底噪的弹幕出现时间（分钟）。"""
    r = rng.random()
    if r < 0.20:
        t = rng.normal(1.8, 1.5)
    elif r < 0.38:
        t = rng.normal(40.0, 2.4)
    elif r < 0.60:
        t = rng.normal(86.0, 3.6)
    else:
        t = rng.uniform(0.3, DURATION_MIN - 1.0)
    return float(np.clip(t, 0.2, DURATION_MIN - 0.2))


def _danmaku_region_pool(t_min: float) -> str | None:
    if t_min <= 5.0:
        return "opening"
    if 36.0 <= t_min <= 44.5:
        return "climax1"
    if 80.0 <= t_min <= 92.5:
        return "climax2"
    return None


def _compose_danmaku(rng: np.random.Generator, label: int, t_min: float) -> tuple[int, str]:
    """返回 (实际标签, 文本)。爆发窗口里的弹幕使用对应场景的主题池。"""
    region = _danmaku_region_pool(t_min)
    if region == "opening":
        txt = _pick(rng, DANMAKU_OPENING)
        lab = 1 if rng.random() < 0.55 else 2
        return lab, txt
    if region == "climax1":
        txt = _pick(rng, DANMAKU_CLIMAX1)
        lab = 2 if rng.random() < 0.85 else (0 if rng.random() < 0.5 else 1)
        return lab, txt
    if region == "climax2":
        txt = _pick(rng, DANMAKU_CLIMAX2)
        lab = 0 if rng.random() < 0.55 else (2 if rng.random() < 0.6 else 1)
        return lab, txt
    if label == 2:
        return 2, _pick(rng, DANMAKU_POS)
    if label == 0:
        return 0, _pick(rng, DANMAKU_NEG)
    return 1, _pick(rng, DANMAKU_NEU)


def _sentence_break(text: str, rng: np.random.Generator) -> str:
    """B站弹幕里常见的空格/标点扰动。"""
    if rng.random() < 0.25 and len(text) > 3:
        pos = len(text) // 2
        return text[:pos] + " " + text[pos:]
    if rng.random() < 0.15:
        return text + _pick(rng, ["！", "！！", "~", "？！", "。。。"])
    return text


def generate_platform(
    platform: str,
    n_comments: int,
    n_danmaku: int,
    rng: np.random.Generator,
    n_videos: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """生成单个平台的评论与弹幕 DataFrame。"""
    # 评论：40% 正面 / 35% 负面 / 25% 中立；另混入约 6% 垃圾文本
    c_labels = rng.choice([2, 0, 1], size=n_comments, p=[0.42, 0.35, 0.23])
    rows = []
    for i in range(n_comments):
        if rng.random() < 0.06:
            text = _pick(rng, GARBAGE_TEXTS)
            gt = -1
        else:
            gt = int(c_labels[i])
            text = _compose_comment(rng, gt, platform)
        ts, hour = _sample_comment_time(rng)
        rows.append(
            {
                "platform": platform,
                "type": "comment",
                "text": text,
                "time_sec": np.nan,
                "time_str": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "hour": hour,
                "like_count": int(rng.poisson(6) if rng.random() < 0.85 else rng.integers(0, 3)),
                "video_id": f"{platform}_video_{int(rng.integers(0, n_videos)) + 1}",
                "user": f"user_{int(rng.integers(0, 99999)):05d}",
                "gt_label": gt,
            }
        )
    comments = pd.DataFrame(rows)

    # 弹幕：64% 普通 / 36% 集中在三个高峰区间内（函数内部按区间换池）
    for _ in range(200):  # 让三个爆发峰值更陡：额外加权采样
        pass
    d_rows = []
    d_labels = rng.choice([2, 0, 1], size=n_danmaku, p=[0.40, 0.32, 0.28])
    for i in range(n_danmaku):
        t_min = _sample_danmaku_time(rng)
        if rng.random() < 0.05:
            text = _pick(rng, GARBAGE_TEXTS)
            gt = -1
        else:
            gt, text = _compose_danmaku(rng, int(d_labels[i]), t_min)
            text = _sentence_break(text, rng)
        sec = round(t_min * 60.0, 1)
        hh = int(sec // 3600)
        mm = int((sec % 3600) // 60)
        ss = int(sec % 60)
        d_rows.append(
            {
                "platform": platform,
                "type": "danmaku",
                "text": text,
                "time_sec": sec,
                "time_str": f"{hh:02d}:{mm:02d}:{ss:02d}",
                "hour": _sample_hour(rng),
                "like_count": 0,
                "video_id": f"{platform}_video_{int(rng.integers(0, n_videos)) + 1}",
                "user": f"user_{int(rng.integers(0, 99999)):05d}",
                "gt_label": gt,
            }
        )
    danmaku = pd.DataFrame(d_rows)
    return comments, danmaku


def demo_dir(data_dir: str | Path) -> Path:
    return Path(data_dir) / "demo"


def generate_demo_data(
    data_dir: str | Path,
    seed: int = 42,
    bilibili_comments: int = 1800,
    bilibili_danmaku: int = 3600,
    tencent_comments: int = 900,
    tencent_danmaku: int = 2200,
) -> dict[str, str]:
    """在 data_dir/demo/ 下生成四个 CSV，返回 {name: path}。"""
    rng = np.random.default_rng(seed)
    out = demo_dir(data_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    specs = [
        ("bilibili", bilibili_comments, bilibili_danmaku, 3),
        ("tencent", tencent_comments, tencent_danmaku, 2),
    ]
    for platform, nc, nd, nv in specs:
        comments, danmaku = generate_platform(platform, nc, nd, rng, n_videos=nv)
        for kind, df in (("comments", comments), ("danmaku", danmaku)):
            p = out / f"{platform}_{kind}.csv"
            df.to_csv(p, index=False, encoding="utf-8-sig")
            paths[f"{platform}_{kind}"] = str(p)
    return paths


def load_platform_frames(data_dir: str | Path, source: str = "demo") -> dict[str, pd.DataFrame]:
    """读取指定数据源下所有 `{platform}_{comments|danmaku}.csv`。

    source='demo' 读 data_dir/demo；其他（bilibili/tencent/raw）读 data_dir/raw。
    """
    base = Path(data_dir) / ("demo" if source == "demo" else "raw")
    frames: dict[str, pd.DataFrame] = {}
    if not base.exists():
        return frames
    for p in sorted(base.glob("*.csv")):
        name = p.stem
        if name.endswith("_comments") or name.endswith("_danmaku"):
            try:
                frames[name] = pd.read_csv(p)
            except pd.errors.EmptyDataError:
                continue
    return frames


def load_combined_dataset(data_dir: str | Path, source: str = "demo") -> tuple[pd.DataFrame, pd.DataFrame]:
    """合并所有平台的评论与弹幕，返回 (comments, danmaku)。"""
    frames = load_platform_frames(data_dir, source)
    comments = [df for k, df in frames.items() if k.endswith("_comments")]
    danmaku = [df for k, df in frames.items() if k.endswith("_danmaku")]
    cdf = pd.concat(comments, ignore_index=True) if comments else pd.DataFrame()
    ddf = pd.concat(danmaku, ignore_index=True) if danmaku else pd.DataFrame()
    return cdf, ddf
