import pandas as pd

from vfm.preprocess import (
    ChineseTokenizer,
    clean_text,
    is_informative,
    preprocess_frame,
    time_sec_to_hms,
)


def test_clean_text_strips_urls_and_noise():
    raw = "  【大鱼海棠】画面太美了 https://b23.tv/abc  @某人  [doge]  真的看哭了...  "
    out = clean_text(raw)
    assert "http" not in out
    assert "@" not in out
    assert "[doge]" not in out
    assert "画面太美了" in out
    assert out == out.strip()


def test_clean_text_handles_non_string():
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""


def test_is_informative_filters_repetitive_text():
    # len(set)/len > 0.5 保留
    assert is_informative("画面很美配乐好听") is True
    assert is_informative("哈哈哈哈哈哈哈哈") is False  # 0.25
    assert is_informative("好看好看好看好看好看") is False
    assert is_informative("") is False
    # 边界：恰好 2/4 = 0.5 不保留
    assert is_informative("好看好看") is False


def test_time_sec_to_hms():
    assert time_sec_to_hms(0) == "00:00:00"
    assert time_sec_to_hms(61.6) == "00:01:01"
    assert time_sec_to_hms(3661) == "01:01:01"
    assert time_sec_to_hms(5400) == "01:30:00"


def test_tokenizer_keeps_user_words_and_drops_stopwords():
    tok = ChineseTokenizer(user_dict=["大鱼海棠", "椿", "湫", "灵婆"])
    tokens = tok.cut("我觉得大鱼海棠的画面非常美，椿和湫还有灵婆都让我感动")
    assert "大鱼海棠" in tokens
    assert "椿" in tokens
    assert "湫" in tokens
    assert "灵婆" in tokens
    assert "我" not in tokens and "的" not in tokens and "非常" not in tokens
    assert all(" " not in t for t in tokens)


def test_preprocess_frame_filters_garbage_and_adds_tokens():
    df = pd.DataFrame(
        {
            "platform": ["bilibili"] * 5,
            "type": ["comment"] * 5,
            "text": [
                "画面太美了配乐也好听",
                "哈哈哈哈哈哈哈哈",
                "",
                "剧情太差了女主自私",
                "人物设定很出彩",
            ],
            "time_sec": [0, 1, 2, 3, 4],
        }
    )
    out, stats = preprocess_frame(df, ChineseTokenizer(user_dict=["大鱼海棠"]), min_unique_ratio=0.5)
    assert stats["input"] == 5
    assert stats["dropped_empty"] == 1
    assert stats["dropped_garbage"] == 1
    assert stats["kept"] == 3
    assert list(out["tokens_str"].str.split().map(len)) == [len(t.split()) for t in out["tokens_str"]]
    assert "画面" in out.iloc[0]["tokens"]
    assert "time_str" in out.columns
