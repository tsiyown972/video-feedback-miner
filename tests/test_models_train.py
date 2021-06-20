import numpy as np
import pandas as pd
import torch

from vfm.dataset import Vocab, lstm_collate, pad_sequences, split_dataframe
from vfm.demo_data import generate_demo_data, load_platform_frames
from vfm.models import BiLSTMClassifier, CharTokenizer, build_tiny_bert, bert_forward
from vfm.preprocess import ChineseTokenizer, preprocess_frame
from vfm.train import Predictor, compute_metrics, predict_dataframe, train_bert, train_lstm


def test_vocab_and_padding():
    v = Vocab.build([["画面", "很美", "画面"], ["音乐", "好听"], ["配乐"]], min_freq=1)
    assert v.stoi["<pad>"] == 0 and v.stoi["<unk>"] == 1
    assert "画面" in v and "不存在" not in v
    assert v.encode(["画面", "不存在", "音乐"], max_len=2) == [v.stoi["画面"], 1]
    t = pad_sequences([[2, 3, 4], [5]], max_len=2)
    assert t.shape == (2, 2) and t[1, 1].item() == 0


def test_split_dataframe_sizes():
    df = pd.DataFrame({"label": [0, 1, 2] * 30, "x": range(90)})
    train, val, test = split_dataframe(df, test_size=0.2, val_size=0.1, seed=0)
    assert len(train) + len(val) + len(test) == 90
    assert len(test) == 18
    assert set(test["label"]) == {0, 1, 2}


def test_bilstm_forward_shape_and_mask():
    torch.manual_seed(0)
    model = BiLSTMClassifier(vocab_size=50, emb_dim=16, hidden_dim=8, num_layers=2, num_classes=3)
    ids = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]])
    mask = (ids != 0).long()
    logits = model(ids, mask)
    assert logits.shape == (2, 3)
    assert torch.isfinite(logits).all()


def test_char_tokenizer_and_tiny_bert_forward():
    tok = CharTokenizer(["画面太美了", "剧情太差了", "配乐好听"])
    batch = tok(["画面太美了", "剧情"], padding=True, truncation=True, max_length=8, return_tensors="pt")
    assert batch["input_ids"].shape == batch["attention_mask"].shape
    assert int(batch["attention_mask"].sum()) == sum(len(tok.encode(t, 8)) for t in ["画面太美了", "剧情"])
    model = build_tiny_bert(tok.vocab_size, num_labels=3, max_position_embeddings=32)
    logits = bert_forward(model, batch, torch.device("cpu"))
    assert logits.shape == (2, 3)


def test_compute_metrics():
    m = compute_metrics([0, 1, 2, 2, 1, 0], [0, 2, 2, 2, 1, 0])
    assert m["n_eval"] == 6
    assert abs(m["accuracy"] - 5 / 6) < 1e-3
    assert len(m["confusion_matrix"]) == 3
    assert "积极" in m["per_class"]


def _toy_labeled_df(tmp_path, n_comments=240, n_danmaku=240):
    generate_demo_data(tmp_path, seed=5, bilibili_comments=n_comments, bilibili_danmaku=n_danmaku, tencent_comments=40, tencent_danmaku=40)
    frames = load_platform_frames(tmp_path, "demo")
    c = frames["bilibili_comments"]
    c = c[c["gt_label"] >= 0].copy().rename(columns={"gt_label": "label"})
    tok = ChineseTokenizer(user_dict=["大鱼海棠", "椿", "湫"])
    c, _ = preprocess_frame(c, tok, min_unique_ratio=0.5)
    return c


def test_train_lstm_and_predictor_roundtrip(tmp_path, cfg):
    cfg = {**cfg, "models": {**cfg["models"], "lstm": {**cfg["models"]["lstm"], "epochs": 2, "batch_size": 32, "emb_dim": 32, "hidden_dim": 32}}}
    df = _toy_labeled_df(tmp_path)
    train, val, test = split_dataframe(df, "label", 0.2, 0.1, seed=42)
    out_dir = tmp_path / "models" / "lstm_comment"
    predictor, res = train_lstm(train, val, test, cfg, out_dir, text_type="comment")
    assert res.model_type == "lstm" and res.text_type == "comment"
    assert 0.0 <= res.accuracy <= 1.0
    assert len(res.confusion_matrix) == 3
    assert (out_dir / "model.pt").exists() and (out_dir / "vocab.json").exists()

    loaded = Predictor.load(out_dir)
    proba, pred = predict_dataframe(loaded, test)
    assert proba.shape == (len(test), 3)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-4)
    assert set(pred.tolist()).issubset({0, 1, 2})


def test_train_bert_tiny_fallback_and_roundtrip(tmp_path, cfg):
    bert_cfg = {**cfg["models"]["bert"], "pretrained": False, "epochs": 1, "batch_size": 32, "max_len": 48}
    cfg = {**cfg, "models": {**cfg["models"], "bert": bert_cfg}}
    df = _toy_labeled_df(tmp_path, n_comments=180, n_danmaku=60)
    train, val, test = split_dataframe(df, "label", 0.2, 0.1, seed=42)
    out_dir = tmp_path / "models" / "bert_comment"
    predictor, res = train_bert(train, val, test, cfg, out_dir, text_type="comment")
    assert res.model_type == "bert"
    assert res.backbone == "tiny-bert"
    assert 0.0 <= res.accuracy <= 1.0
    assert (out_dir / "model" / "config.json").exists()
    loaded = Predictor.load(out_dir)
    proba, pred = predict_dataframe(loaded, test.head(10))
    assert proba.shape == (10, 3) and np.allclose(proba.sum(axis=1), 1.0, atol=1e-4)
