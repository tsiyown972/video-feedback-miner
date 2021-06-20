import pandas as pd
import pytest

from vfm.labeling import (
    LABEL_NEG,
    LABEL_NEU,
    LABEL_POS,
    adjudicate,
    apply_manual_annotations,
    export_annotation_queue,
    label_frame,
    lexicon_label,
    lexicon_score,
    parse_label,
    snow_label_from_score,
    snownlp_score,
)


def test_snow_label_thresholds():
    assert snow_label_from_score(0.9) == LABEL_POS
    assert snow_label_from_score(0.6) == LABEL_POS
    assert snow_label_from_score(0.5) == LABEL_NEU
    assert snow_label_from_score(0.4) == LABEL_NEU
    assert snow_label_from_score(0.1) == LABEL_NEG
    assert snow_label_from_score(float("nan")) == LABEL_NEU


def test_snownlp_scores_are_in_range():
    pos = snownlp_score("画面太美了，音乐也很好听，非常喜欢")
    neg = snownlp_score("剧情太差了，人物很无聊，非常失望")
    assert 0.0 <= pos <= 1.0 and 0.0 <= neg <= 1.0
    assert pos > neg


def test_lexicon_polarity_and_negation():
    assert lexicon_score("画面太美了，配乐好听，非常喜欢") > 0
    assert lexicon_score("剧情太烂了，女主自私毁三观，非常失望") < 0
    # 否定翻转
    assert lexicon_score("不好看") < 0
    assert lexicon_score("不好看") < lexicon_score("不喜欢") or lexicon_score("不喜欢") < 0
    assert lexicon_score("不好看") != lexicon_score("好看")
    assert lexicon_label("画面很美配乐好听太感动了") == LABEL_POS
    assert lexicon_label("剧情烂透了三观不正太失望") == LABEL_NEG
    assert lexicon_label("今天天气还行吧") == LABEL_NEU


def test_adjudicate_agreement_and_heuristic():
    lab, src = adjudicate("画面太美了配乐好听", 0.9, LABEL_POS, 0.9, mode="heuristic")
    assert (lab, src) == (LABEL_POS, "agree")

    # snow 偏正、第二标注偏负、词典强负 → 仲裁为负
    lab, src = adjudicate("剧情太烂了女主自私毁三观太失望", 0.85, LABEL_NEG, 0.95, mode="heuristic")
    assert src == "heuristic"
    assert lab == LABEL_NEG

    # 词典与 snow 强烈偏正，第二标注偏负且置信度低 → 判正
    lab, src = adjudicate("画面太美了配乐好听非常感动喜欢", 0.9, LABEL_NEG, 0.2, mode="heuristic")
    assert lab == LABEL_POS


def test_parse_label_variants():
    assert parse_label("正面") == LABEL_POS
    assert parse_label("积极") == LABEL_POS
    assert parse_label("2") == LABEL_POS
    assert parse_label("负面") == LABEL_NEG
    assert parse_label("消极") == LABEL_NEG
    assert parse_label("0") == LABEL_NEG
    assert parse_label("中立") == LABEL_NEU
    assert parse_label("1") == LABEL_NEU
    with pytest.raises(ValueError):
        parse_label("不知道")


def test_label_frame_and_manual_queue(tmp_path):
    df = pd.DataFrame(
        {
            "id": [0, 1, 2, 3],
            "text": [
                "画面太美了配乐好听非常喜欢",
                "剧情太烂了女主自私毁三观非常失望",
                "今天天气还行吧",
                "大鱼海棠的画面和音乐真的太惊艳了",
            ],
            "type": ["comment"] * 4,
        }
    )
    out, stats = label_frame(df, {"adjudication": "heuristic"})
    assert len(out) == 4
    for col in ["snow_score", "snow_label", "second_label", "label", "label_source", "polarity"]:
        assert col in out.columns
    assert stats["n"] == 4
    assert 0.0 <= stats["agree_rate"] <= 1.0
    assert set(out["label"]).issubset({0, 1, 2})

    # 人工标注队列导出 → 回填
    queue_path = tmp_path / "queue.csv"
    q = export_annotation_queue(out, queue_path)
    assert queue_path.exists() and "human_label" in q.columns
    n_disagree = int((out["label_source"] != "agree").sum())
    assert len(q) == n_disagree

    q["human_label"] = [2, 1, 0, 2][: len(q)]
    q.to_csv(queue_path, index=False, encoding="utf-8-sig")
    merged = apply_manual_annotations(out, queue_path)
    assert (merged.loc[q["id"].values, "label_source"] == "manual").all()
