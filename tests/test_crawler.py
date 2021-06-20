import pandas as pd

from vfm.crawler import _concat_parts, parse_danmaku_xml, parse_tencent_comments, sign_wbi

SAMPLE_XML = """<?xml version="1.0" encoding="UTF-8"?><i>
<chatserver>chat.bilibili.com</chatserver><chatid>123</chatid><maxlimit>8000</maxlimit>
<d p="5.12000,1,25,16777215,1700000000,0,abc123,111">画面太美了</d>
<d p="61.50000,1,25,16777215,1700000060,0,def456,222">看哭了呜呜呜</d>
<d p="3600.00000,1,25,16777215,1700003600,0,ghi789,333"></d>
</i>"""


def test_parse_danmaku_xml():
    df = parse_danmaku_xml(SAMPLE_XML, video_id="BV1xx")
    assert len(df) == 2
    assert df["time_sec"].tolist() == [5.12, 61.5]
    assert df["time_str"].tolist() == ["00:00:05", "00:01:01"]
    assert df["text"].tolist() == ["画面太美了", "看哭了呜呜呜"]
    assert set(df["platform"]) == {"bilibili"} and set(df["type"]) == {"danmaku"}
    assert df["hour"].notna().all()
    empty = parse_danmaku_xml("<i></i>")
    assert len(empty) == 0


def test_sign_wbi_deterministic():
    a = sign_wbi({"keyword": "大鱼海棠", "page": 1, "search_type": "video"}, "abcdefghijklmnopqrstuvwxyz012345", wts=1700000000)
    b = sign_wbi({"page": 1, "search_type": "video", "keyword": "大鱼海棠"}, "abcdefghijklmnopqrstuvwxyz012345", wts=1700000000)
    assert a == b
    assert len(a["w_rid"]) == 32 and a["wts"] == 1700000000


def test_parse_tencent_comments():
    payload = {
        "data": {
            "comments": {
                "1": {"content": "画面太美了", "time": 1700000000, "up": "12", "nick": "阿明"},
                "2": {"content": "", "time": 1700000000},
                "3": {"content": "剧情一般", "createtime": 1700003600, "like": 3},
            }
        }
    }
    rows = parse_tencent_comments(payload, video_id="v1")
    assert len(rows) == 2
    assert rows[0]["platform"] == "tencent" and rows[0]["type"] == "comment"
    assert rows[0]["hour"] is not None and rows[1]["text"] == "剧情一般"


def test_concat_parts_dedupes(tmp_path):
    p1 = tmp_path / "a.csv"
    p2 = tmp_path / "b.csv"
    pd.DataFrame({"text": ["画面美", "剧情差"], "video_id": ["BV1", "BV1"]}).to_csv(p1, index=False)
    pd.DataFrame({"text": ["画面美", "音乐好听"], "video_id": ["BV1", "BV2"]}).to_csv(p2, index=False)
    out = tmp_path / "all.csv"
    df = _concat_parts([p1, p2], out, ["platform", "type", "text", "time_sec", "time_str", "hour", "like_count", "video_id", "user"])
    assert len(df) == 3 and out.exists()
    assert "platform" in df.columns
