"""真实数据抓取：B站（WBI 搜索、评论分页、弹幕 XML）与腾讯视频（评论/弹幕接口，按需配置）。

特性：请求限速 + 重试、逐页落盘、按视频缓存断点续爬、失败不中断整体任务。
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import requests

from vfm.config import data_dir, ensure_dir
from vfm.preprocess import time_sec_to_hms

logger = logging.getLogger(__name__)

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
MIXIN_KEY_ENC_TAB = [
    46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35,
    27, 43, 5, 49, 33, 9, 42, 19, 29, 28, 14, 39, 12, 38, 41, 13,
    37, 48, 7, 16, 24, 55, 40, 61, 26, 17, 0, 1, 60, 51, 30, 4,
    22, 25, 54, 21, 56, 59, 6, 63, 57, 62, 11, 36, 20, 34, 44, 52,
]
_TAG_RE = re.compile(r"<[^>]+>")


class CrawlError(RuntimeError):
    pass


def _new_session(timeout: int = 15) -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": UA, "Referer": "https://www.bilibili.com/"})
    return s


def _request_json(session: requests.Session, url: str, params: dict | None = None, timeout: int = 15, retries: int = 3, headers: dict | None = None) -> dict:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            r = session.get(url, params=params, timeout=timeout, headers=headers)
            r.raise_for_status()
            return r.json()
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(0.8 * (attempt + 1))
    raise CrawlError(f"请求失败 {url}: {last}")


# ---------------- B站 WBI 签名 ----------------
def get_wbi_mixin_key(session: requests.Session, timeout: int = 15) -> str:
    data = _request_json(session, "https://api.bilibili.com/x/web-interface/nav", timeout=timeout, retries=2)
    wbi = (data.get("data") or {}).get("wbi_img") or {}
    img = str(wbi.get("img_url", "")).rsplit("/", 1)[-1].split(".")[0]
    sub = str(wbi.get("sub_url", "")).rsplit("/", 1)[-1].split(".")[0]
    raw = img + sub
    if len(raw) < 32:
        raise CrawlError(f"无法从 nav 接口获取 wbi_img: {data.get('message')}")
    return "".join(raw[i] for i in MIXIN_KEY_ENC_TAB if i < len(raw))[:32]


def sign_wbi(params: dict, mixin_key: str, wts: int | None = None) -> dict:
    signed = {k: "".join(ch for ch in str(v) if ch not in "!'()*") for k, v in params.items()}
    signed["wts"] = int(wts if wts is not None else time.time())
    ordered = {k: signed[k] for k in sorted(signed)}
    query = urllib.parse.urlencode(ordered)
    ordered["w_rid"] = hashlib.md5((query + mixin_key).encode("utf-8")).hexdigest()
    return ordered


def search_videos(session: requests.Session, keyword: str, max_videos: int = 3, timeout: int = 15, retries: int = 3) -> list[dict]:
    """按关键词搜索 B站视频，返回 [{bvid, aid, title, author}]。"""
    mixin = get_wbi_mixin_key(session, timeout)
    params = sign_wbi({"search_type": "video", "keyword": keyword, "page": 1}, mixin)
    data = _request_json(session, "https://api.bilibili.com/x/web-interface/wbi/search/type", params=params, timeout=timeout, retries=retries)
    if data.get("code") != 0:
        raise CrawlError(f"B站搜索失败: {data.get('code')} {data.get('message')}")
    items = ((data.get("data") or {}).get("result") or [])[:max_videos]
    out = []
    for it in items:
        title = _TAG_RE.sub("", str(it.get("title", "")))
        out.append({"bvid": it.get("bvid"), "aid": it.get("aid"), "title": title, "author": it.get("author", ""), "play": it.get("play")})
    return out


def get_video_info(session: requests.Session, bvid: str, timeout: int = 15, retries: int = 3) -> dict:
    data = _request_json(session, "https://api.bilibili.com/x/web-interface/view", params={"bvid": bvid}, timeout=timeout, retries=retries)
    if data.get("code") != 0:
        raise CrawlError(f"获取视频信息失败 {bvid}: {data.get('code')} {data.get('message')}")
    d = data["data"]
    stat = d.get("stat") or {}
    return {
        "bvid": bvid,
        "aid": d.get("aid"),
        "cid": d.get("cid"),
        "title": d.get("title", ""),
        "duration_sec": d.get("duration"),
        "owner": (d.get("owner") or {}).get("name", ""),
        "reply": stat.get("reply"),
        "danmaku": stat.get("danmaku"),
        "view": stat.get("view"),
    }


# ---------------- B站评论 ----------------
def fetch_comments(
    session: requests.Session,
    aid: int | str,
    out_path: str | Path | None = None,
    max_pages: int = 15,
    delay: float = 0.5,
    timeout: int = 15,
    video_id: str = "",
    page_size: int = 20,
) -> pd.DataFrame:
    """分页抓取视频一级评论，逐页落盘；已存在的 rpid 自动跳过（断点续爬）。"""
    rows: list[dict] = []
    seen: set[str] = set()
    if out_path is not None and Path(out_path).exists():
        try:
            old = pd.read_csv(out_path)
            rows = old.to_dict(orient="records")
            seen = {str(x) for x in old.get("rpid", pd.Series(dtype=str)).tolist()}
        except Exception:
            rows, seen = [], set()

    for pn in range(1, int(max_pages) + 1):
        try:
            data = _request_json(
                session,
                "https://api.bilibili.com/x/v2/reply",
                params={"type": 1, "oid": aid, "pn": pn, "ps": page_size, "sort": 1},
                timeout=timeout,
            )
        except CrawlError as exc:
            logger.warning("评论第 %d 页请求失败: %s", pn, exc)
            break
        if data.get("code") != 0:
            logger.warning("评论接口返回错误 code=%s msg=%s，停止翻页", data.get("code"), data.get("message"))
            break
        replies = (data.get("data") or {}).get("replies") or []
        if not replies:
            break
        new_cnt = 0
        for rep in replies:
            rpid = str(rep.get("rpid", ""))
            if rpid in seen:
                continue
            seen.add(rpid)
            content = (rep.get("content") or {}).get("message", "")
            ctime = int(rep.get("ctime", 0) or 0)
            ts = dt.datetime.fromtimestamp(ctime) if ctime else None
            rows.append(
                {
                    "platform": "bilibili",
                    "type": "comment",
                    "text": content,
                    "time_sec": float("nan"),
                    "time_str": ts.strftime("%Y-%m-%d %H:%M:%S") if ts else "",
                    "hour": ts.hour if ts else None,
                    "like_count": int(rep.get("like", 0) or 0),
                    "video_id": video_id or str(aid),
                    "user": (rep.get("member") or {}).get("uname", ""),
                    "rpid": rpid,
                }
            )
            new_cnt += 1
        if out_path is not None:
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(out_path, index=False, encoding="utf-8-sig")
        logger.info("aid=%s 评论第 %d 页新增 %d 条（累计 %d）", aid, pn, new_cnt, len(rows))
        if len(replies) < page_size:
            break
        time.sleep(max(0.0, delay))

    return pd.DataFrame(rows)


# ---------------- B站弹幕 ----------------
def parse_danmaku_xml(xml_text: str, platform: str = "bilibili", video_id: str = "") -> pd.DataFrame:
    """解析 B站弹幕 XML：`<d p="时间,模式,字号,颜色,ctime,池,uid,rowid">文本</d>`。"""
    rows: list[dict] = []
    if not xml_text or "<d " not in xml_text and "<d>" not in xml_text:
        return pd.DataFrame(columns=["platform", "type", "text", "time_sec", "time_str", "hour", "like_count", "video_id", "user"])
    try:
        root = ET.fromstring(xml_text.strip())
    except ET.ParseError as exc:
        raise CrawlError(f"弹幕 XML 解析失败: {exc}") from exc
    for elem in root.iter("d"):
        text = (elem.text or "").strip()
        if not text:
            continue
        parts = (elem.attrib.get("p", "") or "").split(",")
        try:
            sec = float(parts[0])
        except (ValueError, IndexError):
            continue
        ctime = None
        try:
            ctime = int(parts[4]) if len(parts) > 4 and parts[4] else None
        except ValueError:
            ctime = None
        ts = dt.datetime.fromtimestamp(ctime) if ctime else None
        rows.append(
            {
                "platform": platform,
                "type": "danmaku",
                "text": text,
                "time_sec": sec,
                "time_str": time_sec_to_hms(sec),
                "hour": ts.hour if ts else None,
                "like_count": 0,
                "video_id": video_id,
                "user": f"uid:{parts[6]}" if len(parts) > 6 else "",
                "ctime": ctime,
            }
        )
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values("time_sec").reset_index(drop=True)
    return df


def fetch_danmaku(
    session: requests.Session,
    cid: int | str,
    out_path: str | Path | None = None,
    timeout: int = 15,
    video_id: str = "",
    retries: int = 3,
) -> pd.DataFrame:
    """下载指定 cid 的弹幕 XML 并解析落盘（缓存文件存在则直接读取）。"""
    if out_path is not None and Path(out_path).exists():
        try:
            df = pd.read_csv(out_path)
            if len(df):
                return df
        except Exception:
            pass
    url = f"https://comment.bilibili.com/{cid}.xml"
    text = ""
    last: Exception | None = None
    for attempt in range(retries):
        try:
            r = session.get(url, timeout=timeout)
            r.raise_for_status()
            r.encoding = "utf-8"
            text = r.text
            break
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(0.8 * (attempt + 1))
    if not text:
        raise CrawlError(f"弹幕下载失败 cid={cid}: {last}")
    df = parse_danmaku_xml(text, video_id=video_id or str(cid))
    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False, encoding="utf-8-sig")
    return df


# ---------------- 腾讯视频（接口可能随平台调整，需在真实环境验证） ----------------
TENCENT_COMMENT_URL = "https://video.coral.qq.com/varticle/{cid}/comment/v2"
TENCENT_DANMAKU_BASE_URL = "https://dm.video.qq.com/barrage/base/{vid}"
TENCENT_DANMAKU_SEGMENT_URL = "https://dm.video.qq.com/barrage/segment/{vid}/t/{start}/{end}"


def parse_tencent_comments(payload: dict, video_id: str = "") -> list[dict]:
    """解析腾讯视频评论接口返回（兼容常见字段命名）。"""
    data = payload.get("data") if isinstance(payload, dict) else None
    data = data or payload or {}
    comments = data.get("comments") or {}
    if isinstance(comments, dict):
        iterable = comments.values()
    elif isinstance(comments, list):
        iterable = comments
    else:
        iterable = []
    rows = []
    for c in iterable:
        if not isinstance(c, dict):
            continue
        text = c.get("content") or c.get("orititle") or c.get("title") or ""
        if not text:
            continue
        ts = c.get("time") or c.get("createtime") or c.get("create_time") or 0
        try:
            ts = int(ts)
            if ts > 10**12:
                ts //= 1000
            d = dt.datetime.fromtimestamp(ts) if ts else None
        except Exception:
            d = None
        rows.append(
            {
                "platform": "tencent",
                "type": "comment",
                "text": str(text),
                "time_sec": float("nan"),
                "time_str": d.strftime("%Y-%m-%d %H:%M:%S") if d else "",
                "hour": d.hour if d else None,
                "like_count": int(c.get("up") or c.get("like") or 0),
                "video_id": video_id,
                "user": str(c.get("nick") or c.get("nickname") or c.get("userinfo") or ""),
            }
        )
    return rows


def fetch_tencent_comments(session: requests.Session, comment_id: str, max_pages: int = 10, delay: float = 0.6, timeout: int = 15, out_path: str | Path | None = None) -> pd.DataFrame:
    """腾讯视频评论分页（cursor 翻页），不保证所有视频可用。"""
    rows: list[dict] = []
    cursor = 0
    for page in range(int(max_pages)):
        try:
            payload = _request_json(
                session,
                TENCENT_COMMENT_URL.format(cid=comment_id),
                params={"cursor": cursor, "num": 30, "source": 1, "_": int(time.time() * 1000)},
                timeout=timeout,
                retries=2,
                headers={"Referer": "https://v.qq.com/"},
            )
        except CrawlError as exc:
            logger.warning("腾讯评论请求失败: %s", exc)
            break
        new_rows = parse_tencent_comments(payload, video_id=comment_id)
        rows.extend(new_rows)
        data = payload.get("data") or {}
        next_cursor = data.get("cursor") or (data.get("commentid") or [None])[-1] if isinstance(data, dict) else None
        if not new_rows or next_cursor in (None, cursor) or page + 1 >= max_pages:
            break
        cursor = next_cursor
        if out_path is not None and rows:
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(out_path, index=False, encoding="utf-8-sig")
        time.sleep(delay)
    return pd.DataFrame(rows)


def fetch_tencent_danmaku(session: requests.Session, vid: str, timeout: int = 15, delay: float = 0.4) -> pd.DataFrame:
    """腾讯视频弹幕（base 索引 + 分段接口）。接口结构若变更会抛出 CrawlError 说明原因。"""
    base = _request_json(session, TENCENT_DANMAKU_BASE_URL.format(vid=vid), timeout=timeout, retries=2, headers={"Referer": "https://v.qq.com/"})
    segs = base.get("segment_index") or base.get("barrage_list") or []
    if not segs:
        raise CrawlError("腾讯弹幕 base 接口未返回 segment_index，请用 Fiddler 确认真实 vid 与接口结构")
    rows = []
    for seg in segs:
        if isinstance(seg, dict):
            start = seg.get("segment_start") or seg.get("start") or seg.get("time_start")
            end = seg.get("segment_end") or seg.get("end") or seg.get("time_end")
        else:
            continue
        if start is None or end is None:
            continue
        try:
            payload = _request_json(session, TENCENT_DANMAKU_SEGMENT_URL.format(vid=vid, start=start, end=end), timeout=timeout, retries=2, headers={"Referer": "https://v.qq.com/"})
        except CrawlError:
            continue
        items = payload.get("barrage_list") or payload.get("data", {}).get("barrage_list") or []
        for it in items:
            text = str(it.get("content") or it.get("text") or "").strip()
            if not text:
                continue
            sec = float(it.get("time_offset") or it.get("time") or 0) / 1000.0
            rows.append(
                {
                    "platform": "tencent",
                    "type": "danmaku",
                    "text": text,
                    "time_sec": round(sec, 1),
                    "time_str": time_sec_to_hms(sec),
                    "hour": None,
                    "like_count": 0,
                    "video_id": vid,
                    "user": "",
                }
            )
        time.sleep(delay)
    return pd.DataFrame(rows)


# ---------------- 抓取编排 ----------------
def _concat_parts(part_paths: list[Path], out_csv: Path, columns: list[str]) -> pd.DataFrame:
    frames = []
    for p in part_paths:
        if p.exists():
            try:
                frames.append(pd.read_csv(p))
            except Exception:
                continue
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)
    for c in columns:
        if c not in df.columns:
            df[c] = None
    df = df.drop_duplicates(subset=["text", "video_id"]).reset_index(drop=True)
    ensure_dir(out_csv.parent)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    return df


def crawl_bilibili(cfg: dict) -> dict:
    ccfg = cfg["crawler"]
    timeout = int(ccfg.get("timeout", 15))
    delay = float(ccfg.get("delay_seconds", 0.5))
    raw = ensure_dir(data_dir(cfg) / "raw")
    parts = ensure_dir(raw / "_parts")
    import os

    session = _new_session(timeout)
    cookie = (ccfg.get("bilibili") or {}).get("cookie") or os.environ.get("BILI_COOKIE", "")
    if cookie:
        session.headers["Cookie"] = cookie

    bvid = (ccfg.get("bilibili") or {}).get("bvid") or ""
    if bvid:
        videos = [{"bvid": bvid, "title": ""}]
    else:
        videos = search_videos(session, ccfg.get("keyword", "大鱼海棠"), max_videos=int(ccfg.get("max_videos", 3)), timeout=timeout)
    if not videos:
        raise CrawlError("B站搜索没有返回视频")
    logger.info("B站待抓取视频: %s", [(v["bvid"], v.get("title", "")[:20]) for v in videos])

    infos = []
    comment_parts = []
    for v in videos:
        try:
            info = get_video_info(session, v["bvid"], timeout=timeout)
        except CrawlError as exc:
            logger.warning("跳过视频 %s: %s", v["bvid"], exc)
            continue
        infos.append(info)
        part = parts / f"bilibili_comments_{info['bvid']}.csv"
        fetch_comments(session, info["aid"], out_path=part, max_pages=int(ccfg.get("max_comment_pages", 15)), delay=delay, timeout=timeout, video_id=info["bvid"])
        comment_parts.append(part)
        time.sleep(delay)

    danmaku_parts = []
    for info in infos[: int(ccfg.get("max_danmaku_videos", 3))]:
        part = parts / f"bilibili_danmaku_{info['bvid']}.csv"
        try:
            fetch_danmaku(session, info["cid"], out_path=part, timeout=timeout, video_id=info["bvid"])
            danmaku_parts.append(part)
        except CrawlError as exc:
            logger.warning("弹幕抓取失败 %s: %s", info["bvid"], exc)
        time.sleep(delay)

    base_cols = ["platform", "type", "text", "time_sec", "time_str", "hour", "like_count", "video_id", "user"]
    comments = _concat_parts(comment_parts, raw / "bilibili_comments.csv", base_cols)
    danmaku = _concat_parts(danmaku_parts, raw / "bilibili_danmaku.csv", base_cols)
    meta = {
        "source": "bilibili",
        "keyword": ccfg.get("keyword"),
        "videos": infos,
        "n_comments": int(len(comments)),
        "n_danmaku": int(len(danmaku)),
    }
    with open(raw / "bilibili_crawl_meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    logger.info("B站抓取完成：%d 个视频，评论 %d 条，弹幕 %d 条", len(infos), len(comments), len(danmaku))
    return meta


def crawl_tencent(cfg: dict) -> dict:
    ccfg = cfg["crawler"]
    tcfg = ccfg.get("tencent") or {}
    vid = tcfg.get("vid") or ""
    cid = tcfg.get("comment_id") or vid
    if not vid and not cid:
        raise CrawlError("请在 config.yaml 的 crawler.tencent.vid / comment_id 中提供腾讯视频 vid 或评论 id（可用 Fiddler 抓包获得）")
    raw = ensure_dir(data_dir(cfg) / "raw")
    session = _new_session(int(ccfg.get("timeout", 15)))
    comments_path = raw / "tencent_comments.csv"
    danmaku_path = raw / "tencent_danmaku.csv"
    comments = fetch_tencent_comments(session, cid, max_pages=int(ccfg.get("max_comment_pages", 10)), delay=float(ccfg.get("delay_seconds", 0.5)), timeout=int(ccfg.get("timeout", 15)), out_path=comments_path)
    if len(comments):
        base_cols = ["platform", "type", "text", "time_sec", "time_str", "hour", "like_count", "video_id", "user"]
        comments = _concat_parts([comments_path], comments_path, base_cols)
    danmaku = pd.DataFrame()
    if vid:
        try:
            danmaku = fetch_tencent_danmaku(session, vid, timeout=int(ccfg.get("timeout", 15)), delay=float(ccfg.get("delay_seconds", 0.4)))
            if len(danmaku):
                danmaku.to_csv(danmaku_path, index=False, encoding="utf-8-sig")
        except CrawlError as exc:
            logger.warning("腾讯弹幕抓取失败: %s", exc)
    meta = {"source": "tencent", "vid": vid, "comment_id": cid, "n_comments": int(len(comments)), "n_danmaku": int(len(danmaku))}
    with open(raw / "tencent_crawl_meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    return meta


def crawl(cfg: dict, source: str = "bilibili") -> dict:
    if source == "bilibili":
        return crawl_bilibili(cfg)
    if source == "tencent":
        return crawl_tencent(cfg)
    raise ValueError(f"不支持的抓取源: {source}")
