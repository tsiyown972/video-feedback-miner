from pathlib import Path

import pandas as pd

from vfm.report import ReportBuilder
from vfm.visualize import (
    plot_bar,
    plot_danmaku_density,
    plot_flow_diagram,
    plot_hourly_bar,
    plot_sentiment_curve,
    plot_sentiment_grid,
    plot_sentiment_pie,
    plot_topic_bars,
    plot_wordcloud,
)


def test_all_chart_functions_write_png(tmp_path):
    paths = [
        plot_sentiment_pie({"消极": 30, "中立": 20, "积极": 50}, tmp_path / "pie.png"),
        plot_danmaku_density([0, 10, 20, 30], [0.01, 0.02, 0.015, 0.005], tmp_path / "density.png", title="弹幕密度"),
        plot_hourly_bar(pd.Series([5] * 24), tmp_path / "hourly.png", title="各个时段弹幕数量"),
        plot_sentiment_curve(list(range(20)), [0.1 * (i % 5 - 2) for i in range(20)], tmp_path / "curve.png"),
        plot_sentiment_grid(
            [
                {"timeline_y": [0.1, -0.2, 0.3], "label": "00:00~00:04（10条）"},
                {"timeline_y": [0.2, 0.4], "label": "00:38~00:42（8条）"},
            ],
            tmp_path / "grid.png",
        ),
        plot_wordcloud({"画面": 20, "音乐": 12, "剧情": 8, "女主": 6}, tmp_path / "wc.png", title="词云"),
        plot_topic_bars([[("画面", 0.3), ("国风", 0.2)], [("剧情", 0.25)]], tmp_path / "topics.png", title="主题"),
        plot_flow_diagram([["A", "B", "C"], ["D", "E", "F"]], tmp_path / "flow.png"),
        plot_bar([("B站", 0.7), ("腾讯", 0.6)], tmp_path / "bar.png", title="重合率", pct=True),
    ]
    for p in paths:
        f = Path(p)
        assert f.exists() and f.stat().st_size > 2000, p


def test_report_builder_html_and_markdown(tmp_path):
    img = tmp_path / "fig.png"
    plot_sentiment_pie({"消极": 1, "中立": 1, "积极": 2}, img, title="测试图")

    rep = ReportBuilder("测试报告", "副标题", "元信息")
    rep.h("一、概述")
    rep.p("正文 <b>不是标签</b>")
    rep.bullets(["要点一", "要点二"])
    rep.cards([("指标", "12 条")])
    rep.table(pd.DataFrame({"列A": [1, 2], "列B": ["甲", "乙"]}), "表 1：示例")
    rep.note("这是一条提示")
    rep.image(img, "图 1：饼图")
    rep.images_grid([(img, "图 A"), (img, "图 B")])

    html_path = tmp_path / "reports" / "report.html"
    md_path = tmp_path / "reports" / "report.md"
    rep.save(html_path, md_path)
    html = html_path.read_text(encoding="utf-8")
    md = md_path.read_text(encoding="utf-8")

    assert "测试报告" in html and "data:image/png;base64," in html
    assert "&lt;b&gt;" in html  # 文本被转义
    assert "表 1：示例" in html and "表 1：示例" in md
    assert "](../fig.png)" in md
    assert "这是一条提示" in md and "- 要点一" in md
