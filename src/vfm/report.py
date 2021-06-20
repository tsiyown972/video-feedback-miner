"""报告生成：把各阶段结果汇总为单文件 HTML（图片 base64 内嵌）与 Markdown。"""
from __future__ import annotations

import base64
import html as html_lib
import os
from pathlib import Path

import pandas as pd

_CSS = """
:root { --ink:#1f2937; --muted:#6b7280; --line:#dfe5ee; --accent:#2F5597; --bg:#f4f6fa; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink);
  font-family: "Microsoft YaHei","PingFang SC","Noto Sans CJK SC","Source Han Sans SC",sans-serif;
  line-height:1.75; font-size:15px; }
.page { max-width: 1060px; margin: 28px auto 60px; background:#fff; padding: 46px 56px 60px;
  box-shadow: 0 4px 24px rgba(15,23,42,.07); border-radius: 10px; }
header h1 { font-size: 26px; text-align:center; margin: 0 0 6px; letter-spacing:.5px; }
header .subtitle { text-align:center; color:var(--muted); font-size:14px; margin-bottom: 6px; }
header .meta { text-align:center; color:#9aa3b2; font-size:12.5px; margin-bottom: 22px; }
.toc { background:#f8fafc; border:1px solid var(--line); border-radius:8px; padding:12px 22px; margin: 18px 0 26px; font-size:13.5px; }
.toc b { color:var(--accent); }
.toc a { color:#334155; text-decoration:none; margin-right: 14px; line-height:2.1; white-space:nowrap; }
.toc a:hover { color:var(--accent); text-decoration:underline; }
h2 { font-size: 20px; margin: 34px 0 12px; padding-left: 12px; border-left: 4px solid var(--accent); }
h3 { font-size: 16.5px; margin: 24px 0 8px; color:#243b63; }
p { margin: 8px 0; text-align: justify; }
ul, ol { margin: 8px 0 8px 22px; padding: 0; }
li { margin: 4px 0; }
code { background:#f1f5f9; padding: 1px 5px; border-radius:4px; font-size:13px; }
.note { background:#fff8e6; border:1px solid #f2dfae; border-radius:6px; padding:10px 14px; margin:12px 0; font-size:13.5px; color:#6b4e16; }
.grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 14px 0; }
.card { background:#f8fafc; border:1px solid var(--line); border-radius:8px; padding: 12px 14px; }
.card .v { font-size: 20px; font-weight: 600; color: var(--accent); }
.card .k { font-size: 12.5px; color: var(--muted); }
.table-wrap { overflow-x:auto; margin: 12px 0 18px; }
table { border-collapse: collapse; width: 100%; font-size: 13.3px; }
th, td { border: 1px solid var(--line); padding: 7px 10px; text-align: left; vertical-align: top; }
th { background:#eef2f8; font-weight:600; white-space:nowrap; }
tbody tr:nth-child(even) { background:#fafbfd; }
.caption { color:var(--muted); font-size:13px; margin: 6px 0 16px; text-align:center; }
figure { margin: 16px 0 22px; text-align:center; }
figure img { max-width: 100%; border:1px solid #e5e9f0; border-radius:6px; background:#fff; }
figcaption { color:var(--muted); font-size:13px; margin-top: 6px; }
.fig-grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap: 14px; }
footer { color:#9aa3b2; font-size:12px; text-align:center; margin-top: 36px; border-top:1px solid var(--line); padding-top: 14px; }
@media (max-width: 720px) { .page { padding: 26px 18px; } }
"""


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for row in df.astype(str).itertuples(index=False):
        cells = [str(v).replace("|", "\\|").replace("\n", " ").strip() for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _image_to_data_uri(path: str | Path) -> str:
    p = Path(path)
    ext = p.suffix.lower().lstrip(".") or "png"
    mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"
    data = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{data}"


class ReportBuilder:
    """轻量报告构建器：按顺序收集块，渲染为 HTML / Markdown。"""

    def __init__(self, title: str, subtitle: str = "", meta: str = ""):
        self.title = title
        self.subtitle = subtitle
        self.meta = meta
        self.blocks: list[dict] = []

    # ---------- 内容块 ----------
    def h(self, text: str, level: int = 2, anchor: str | None = None):
        anchor = anchor or f"sec{len([b for b in self.blocks if b['type'] == 'heading']) + 1}"
        self.blocks.append({"type": "heading", "text": text, "level": level, "anchor": anchor})
        return self

    def p(self, text: str, raw: bool = False):
        self.blocks.append({"type": "p", "text": text, "raw": raw})
        return self

    def note(self, text: str):
        self.blocks.append({"type": "note", "text": text})
        return self

    def bullets(self, items: list[str]):
        self.blocks.append({"type": "ul", "items": list(items)})
        return self

    def cards(self, items: list[tuple[str, str]]):
        self.blocks.append({"type": "cards", "items": list(items)})
        return self

    def table(self, df: pd.DataFrame | str, caption: str = ""):
        if isinstance(df, pd.DataFrame):
            body = df.to_html(index=False, border=0, escape=True)
            md = _df_to_markdown(df) if len(df) else ""
        else:
            body = str(df)
            md = ""
        self.blocks.append({"type": "table", "html": body, "md": md, "caption": caption})
        return self

    def image(self, path: str | Path, caption: str = "", md_base: Path | None = None):
        self.blocks.append({"type": "image", "path": str(path), "caption": caption, "md_base": str(md_base) if md_base else ""})
        return self

    def images_grid(self, items: list[tuple[str, str]]):
        self.blocks.append({"type": "image_grid", "items": [(str(p), c) for p, c in items]})
        return self

    # ---------- 渲染 ----------
    def render_html(self) -> str:
        toc = []
        body: list[str] = []
        for b in self.blocks:
            t = b["type"]
            if t == "heading":
                lvl = min(6, max(2, int(b["level"])))
                if lvl == 2:
                    toc.append(f'<a href="#{b["anchor"]}">{html_lib.escape(b["text"])}</a>')
                body.append(f'<h{lvl} id="{b["anchor"]}">{html_lib.escape(b["text"])}</h{lvl}>')
            elif t == "p":
                text = b["text"] if b["raw"] else html_lib.escape(b["text"])
                body.append(f"<p>{text}</p>")
            elif t == "note":
                body.append(f'<div class="note">{html_lib.escape(b["text"])}</div>')
            elif t == "ul":
                lis = "".join(f"<li>{html_lib.escape(i)}</li>" for i in b["items"])
                body.append(f"<ul>{lis}</ul>")
            elif t == "cards":
                cards = "".join(
                    f'<div class="card"><div class="v">{html_lib.escape(v)}</div><div class="k">{html_lib.escape(k)}</div></div>'
                    for k, v in b["items"]
                )
                body.append(f'<div class="grid">{cards}</div>')
            elif t == "table":
                cap = f'<div class="caption">{html_lib.escape(b["caption"])}</div>' if b["caption"] else ""
                body.append(f'<div class="table-wrap">{b["html"]}</div>{cap}')
            elif t == "image":
                p = Path(b["path"])
                if p.exists():
                    uri = _image_to_data_uri(p)
                    cap = f"<figcaption>{html_lib.escape(b['caption'])}</figcaption>" if b["caption"] else ""
                    body.append(f'<figure><img src="{uri}" alt="{html_lib.escape(p.stem)}">{cap}</figure>')
            elif t == "image_grid":
                figs = []
                for pth, cap in b["items"]:
                    p = Path(pth)
                    if not p.exists():
                        continue
                    uri = _image_to_data_uri(p)
                    figs.append(f'<figure><img src="{uri}" alt="{html_lib.escape(p.stem)}"><figcaption>{html_lib.escape(cap)}</figcaption></figure>')
                if figs:
                    body.append(f'<div class="fig-grid">{"".join(figs)}</div>')

        toc_html = f'<div class="toc"><b>目录：</b>{"".join(toc)}</div>' if toc else ""
        meta_html = f'<div class="meta">{html_lib.escape(self.meta)}</div>' if self.meta else ""
        sub_html = f'<div class="subtitle">{html_lib.escape(self.subtitle)}</div>' if self.subtitle else ""
        return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html_lib.escape(self.title)}</title>
<style>{_CSS}</style>
</head>
<body>
<div class="page">
<header><h1>{html_lib.escape(self.title)}</h1>{sub_html}{meta_html}</header>
{toc_html}
{"".join(body)}
<footer>video-feedback-miner · 图表与指标均来自本次运行输出</footer>
</div>
</body>
</html>"""

    def render_markdown(self, base_dir: Path | None = None) -> str:
        lines: list[str] = [f"# {self.title}", ""]
        if self.subtitle:
            lines += [f"> {self.subtitle}", ""]
        if self.meta:
            lines += [f"*{self.meta}*", ""]
        for b in self.blocks:
            t = b["type"]
            if t == "heading":
                lines += ["#" * min(6, max(2, int(b["level"]))) + " " + b["text"], ""]
            elif t == "p":
                lines += [b["text"], ""]
            elif t == "note":
                lines += [f"> {b['text']}", ""]
            elif t == "ul":
                lines += [f"- {i}" for i in b["items"]] + [""]
            elif t == "cards":
                lines += ["| 指标 | 数值 |", "|---|---|"] + [f"| {k} | {v} |" for k, v in b["items"]] + [""]
            elif t == "table":
                if b["md"]:
                    lines += [b["md"], ""]
                if b["caption"]:
                    lines += [f"*{b['caption']}*", ""]
            elif t == "image":
                p = Path(b["path"])
                if p.exists():
                    rel = os.path.relpath(p, base_dir).replace("\\", "/") if base_dir else str(p).replace("\\", "/")
                    lines += [f"![{b['caption'] or p.stem}]({rel})"]
                    if b["caption"]:
                        lines += ["", f"*{b['caption']}*"]
                    lines += [""]
            elif t == "image_grid":
                for pth, cap in b["items"]:
                    p = Path(pth)
                    if p.exists():
                        rel = os.path.relpath(p, base_dir).replace("\\", "/") if base_dir else str(p).replace("\\", "/")
                        lines += [f"![{cap or p.stem}]({rel})", "", f"*{cap}*", ""]
        return "\n".join(lines)

    def save(self, html_path: str | Path, md_path: str | Path | None = None) -> str:
        html_path = Path(html_path)
        html_path.parent.mkdir(parents=True, exist_ok=True)
        html_path.write_text(self.render_html(), encoding="utf-8")
        if md_path is not None:
            md_path = Path(md_path)
            md_path.parent.mkdir(parents=True, exist_ok=True)
            md_path.write_text(self.render_markdown(base_dir=md_path.parent), encoding="utf-8")
        return str(html_path)
