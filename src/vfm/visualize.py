"""图表绘制：全部保存为 PNG（matplotlib / wordcloud），中文字体自动适配 Windows。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

_PIE_COLORS = {"消极": "#4472C4", "中立": "#ED7D31", "积极": "#A5A5A5"}
_FONT_CANDIDATES = [
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/simsun.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]


def setup_matplotlib() -> None:
    try:
        plt.style.use("seaborn-v0_8-darkgrid")
    except Exception:
        pass
    # 必须在 style.use 之后再设字体，否则会被 seaborn 样式重置为 Arial
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 150
    plt.rcParams["axes.titlesize"] = 13
    plt.rcParams["axes.labelsize"] = 11


def find_chinese_font() -> str | None:
    for p in _FONT_CANDIDATES:
        if Path(p).exists():
            return p
    return None


def _prep(path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def plot_sentiment_pie(counts: dict, out_path, title: str = "Bert情感分析") -> str:
    """图 3：不同情感类型占比饼图。counts 形如 {'消极':n,'中立':n,'积极':n}。"""
    setup_matplotlib()
    labels = [k for k in ["消极", "中立", "积极"] if counts.get(k, 0) > 0]
    vals = [counts[k] for k in labels]
    if not vals:
        labels, vals = ["无数据"], [1]
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    colors = [_PIE_COLORS.get(k, "#999999") for k in labels]
    wedges, _ = ax.pie(vals, colors=colors, startangle=90, counterclock=False, wedgeprops={"linewidth": 1.2, "edgecolor": "white"})
    total = sum(vals)
    legend_labels = [f"{k} {v} ({v / total * 100:.1f}%)" for k, v in zip(labels, vals)]
    ax.legend(wedges, legend_labels, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=min(3, len(labels)), frameon=False)
    ax.set_title(title, fontsize=14, pad=14)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(_prep(out_path), bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def plot_danmaku_density(x_minutes, density, out_path, title: str = "大鱼海棠弹幕密度") -> str:
    """图 6：弹幕密度曲线（分钟）。"""
    setup_matplotlib()
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(x_minutes, density, color="#1f77b4", linewidth=2.2, label="弹幕密度")
    ax.fill_between(x_minutes, density, color="#1f77b4", alpha=0.10)
    ax.set_xlabel("时间/分")
    ax.set_ylabel("百分比（密度）")
    ax.set_title(title)
    ax.set_xlim(0, max(x_minutes) if len(x_minutes) else 1)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(_prep(out_path))
    plt.close(fig)
    return str(out_path)


def plot_hourly_bar(counts: pd.Series, out_path, title: str = "大鱼海棠各个时段弹幕数量") -> str:
    """图 7：0~23 点弹幕数量柱状图。"""
    setup_matplotlib()
    counts = counts.reindex(range(24), fill_value=0)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.bar(counts.index, counts.values, width=0.85, color="#1f77b4")
    ax.set_xlabel("时间段")
    ax.set_ylabel("弹幕数量")
    ax.set_title(title)
    ax.set_xticks(range(0, 24, 1))
    fig.tight_layout()
    fig.savefig(_prep(out_path))
    plt.close(fig)
    return str(out_path)


def plot_sentiment_curve(x, y, out_path, title: str = "Analysis of Sentiments", highlight: bool = False) -> str:
    """图 8：某个爆发窗口内逐条弹幕的情感值折线。"""
    setup_matplotlib()
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    ax.plot(list(range(len(y))), y, color="#111111", linewidth=1.4)
    if len(y):
        ax.axhline(0.0, color="#888888", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Number")
    ax.set_ylabel("Sentiment")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(_prep(out_path))
    plt.close(fig)
    return str(out_path)


def plot_sentiment_grid(details: list[dict], out_path, suptitle: str = "弹幕集中时段情感分析") -> str:
    """多个爆发窗口的情感折线拼图。"""
    setup_matplotlib()
    n = len(details)
    if n == 0:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "无爆发窗口", ha="center", va="center")
        ax.axis("off")
        fig.savefig(_prep(out_path))
        plt.close(fig)
        return str(out_path)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 3.2 * rows), squeeze=False)
    for i, d in enumerate(details):
        ax = axes[i // cols][i % cols]
        y = d.get("timeline_y", [])
        ax.plot(range(len(y)), y, color="#111111", linewidth=1.2)
        ax.axhline(0.0, color="#888888", linewidth=0.7, linestyle="--")
        label = d.get("label") or f"{d.get('start_time', '')[3:]}~{d.get('end_time', '')[3:]} ({d.get('count', 0)}条)"
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("Number", fontsize=8)
        ax.set_ylabel("Sentiment", fontsize=8)
        ax.tick_params(labelsize=8)
    for j in range(n, rows * cols):
        axes[j // cols][j % cols].axis("off")
    fig.suptitle(suptitle, fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(_prep(out_path))
    plt.close(fig)
    return str(out_path)


def plot_wordcloud(freq: dict[str, float], out_path, title: str = "", max_words: int = 120) -> str:
    """词云图。"""
    from wordcloud import WordCloud

    p = _prep(out_path)
    if not freq:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "无词频数据", ha="center", va="center")
        ax.axis("off")
        ax.set_title(title)
        fig.savefig(p)
        plt.close(fig)
        return str(p)
    font = find_chinese_font()
    wc = WordCloud(
        font_path=font,
        width=900,
        height=460,
        background_color="white",
        max_words=max_words,
        colormap="viridis",
        prefer_horizontal=0.85,
    ).generate_from_frequencies(freq)
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    if title:
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(p)
    plt.close(fig)
    return str(p)


def plot_topic_bars(topics: list[list[tuple[str, float]]], out_path, title: str = "", max_words: int = 10) -> str:
    """每个主题 top 词的横向条形图。"""
    setup_matplotlib()
    n = len(topics)
    if n == 0:
        return plot_wordcloud({}, out_path, title)
    fig, axes = plt.subplots(n, 1, figsize=(7.2, 2.5 * n + 0.5), squeeze=False)
    for i, topic in enumerate(topics):
        ax = axes[i][0]
        top = topic[:max_words][::-1]
        words = [w for w, _ in top]
        vals = [v for _, v in top]
        ax.barh(words, vals, color="#4C72B0")
        ax.set_title(f"主题{i + 1}", fontsize=11)
        ax.tick_params(labelsize=9)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(_prep(out_path))
    plt.close(fig)
    return str(out_path)


def plot_bar(items: list[tuple[str, float]], out_path, title: str = "", xlabel: str = "", ylabel: str = "", color: str = "#4C72B0", pct: bool = False) -> str:
    """通用条形图（关键词权重、跨平台重合率等）。"""
    setup_matplotlib()
    fig, ax = plt.subplots(figsize=(7.2, max(2.6, 0.42 * len(items) + 1.2)))
    if not items:
        ax.text(0.5, 0.5, "无数据", ha="center", va="center")
        ax.axis("off")
    else:
        labels = [k for k, _ in items][::-1]
        vals = [v for _, v in items][::-1]
        bars = ax.barh(labels, vals, color=color)
        for b, v in zip(bars, vals):
            ax.text(b.get_width(), b.get_y() + b.get_height() / 2, f" {v * 100:.1f}%" if pct else f" {v:.3g}", va="center", fontsize=8)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(_prep(out_path))
    plt.close(fig)
    return str(out_path)


def plot_flow_diagram(steps: list[list[str]], out_path, title: str = "整体技术思路") -> str:
    """图 1：整体技术流程框图。steps 为按行的节点文本列表。"""
    setup_matplotlib()
    n_rows = len(steps)
    max_cols = max(len(r) for r in steps)
    fig_w = max(6.5, 3.6 * max_cols)
    fig_h = max(2.2, 1.55 * n_rows + 0.6)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(0, max_cols * 4)
    ax.set_ylim(0, n_rows * 1.8)
    ax.axis("off")

    # 蛇形排布：偶数行从左到右，奇数行从右到左，行尾垂直向下接下一行行首
    positions: list[list[tuple[float, float, float, float]]] = []
    for r, row in enumerate(steps):
        y = (n_rows - 1 - r) * 1.8 + 0.45
        row_pos = []
        for c, text in enumerate(row):
            x = c * 4 + 0.3
            box_w, box_h = 3.4, 1.05
            patch = FancyBboxPatch((x, y), box_w, box_h, boxstyle="round,pad=0.03,rounding_size=0.12", linewidth=1.1, edgecolor="#2F5597", facecolor="#EAF0FA")
            ax.add_patch(patch)
            ax.text(x + box_w / 2, y + box_h / 2, text, ha="center", va="center", fontsize=9.5, color="#1F2D3D", wrap=True)
            row_pos.append((x, y, box_w, box_h))
        if r % 2 == 1:
            row_pos = row_pos[::-1]
        positions.append(row_pos)

    for row_pos in positions:
        for c in range(len(row_pos) - 1):
            a, b = row_pos[c], row_pos[c + 1]
            ya = a[1] + a[3] / 2
            yb = b[1] + b[3] / 2
            if b[0] > a[0]:  # 从左向右
                p1, p2 = (a[0] + a[2], ya), (b[0], yb)
            else:  # 蛇形回折：从右向左
                p1, p2 = (a[0], ya), (b[0] + b[2], yb)
            ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=12, linewidth=1.1, color="#2F5597"))
    for r in range(n_rows - 1):
        src = positions[r][-1]
        dst = positions[r + 1][0]
        ax.add_patch(
            FancyArrowPatch(
                (src[0] + src[2] / 2, src[1]),
                (dst[0] + dst[2] / 2, dst[1] + dst[3]),
                arrowstyle="-|>", mutation_scale=12, linewidth=1.1, color="#2F5597",
            )
        )
    ax.set_title(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(_prep(out_path))
    plt.close(fig)
    return str(out_path)


def plot_cluster_scatter(doc_topic: np.ndarray, out_path, title: str = "") -> str:
    """文档在主题空间中的分布散点图（pyLDAvis 的静态补充）。"""
    setup_matplotlib()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    if doc_topic is not None and len(doc_topic):
        dt = np.asarray(doc_topic, dtype=float)
        if dt.shape[1] >= 2:
            dominant = dt.argmax(axis=1)
            for k in range(dt.shape[1]):
                m = dominant == k
                if m.any():
                    ax.scatter(dt[m, 0], dt[m, 1], s=10, alpha=0.55, label=f"主题{k + 1}")
            ax.legend(frameon=False, fontsize=8)
            ax.set_xlabel("主题1 概率")
            ax.set_ylabel("主题2 概率")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(_prep(out_path))
    plt.close(fig)
    return str(out_path)
