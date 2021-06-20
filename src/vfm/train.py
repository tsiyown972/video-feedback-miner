"""训练与推理：BERT / LSTM 训练、评估、模型对比（表 1）与全量预测。"""
from __future__ import annotations

import copy
import functools
import json
import logging
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from torch.utils.data import DataLoader

from vfm.config import ensure_dir
from vfm.dataset import (
    BertDataset,
    LSTMDataset,
    Vocab,
    ensure_token_column,
    lstm_collate,
    split_dataframe,
)
from vfm.models import (
    BiLSTMClassifier,
    CharTokenizer,
    bert_forward,
    build_tiny_bert,
    load_pretrained_bert,
    softmax_np,
)
from vfm.preprocess import ChineseTokenizer, LABEL_NAMES, make_tokenizer

logger = logging.getLogger(__name__)

# 降低第三方库刷屏日志（HF/httpx 等）
for _noisy in ("httpx", "httpx2", "huggingface_hub", "transformers", "urllib3"):
    logging.getLogger(_noisy).setLevel(logging.ERROR)

TEXT_TYPE_NAMES = {"comment": "评论", "danmaku": "弹幕"}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(list(y_true), dtype=int)
    y_pred = np.asarray(list(y_pred), dtype=int)
    labels = [0, 1, 2]
    p, r, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    per_class = {
        LABEL_NAMES[i]: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4), "f1": round(float(f1[i]), 4), "support": int(support[i])}
        for i in labels
    }
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)), 4),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "n_eval": int(len(y_true)),
    }


@dataclass
class ModelResult:
    model_type: str
    text_type: str
    accuracy: float
    macro_f1: float
    weighted_f1: float
    per_class: dict = field(default_factory=dict)
    confusion_matrix: list = field(default_factory=list)
    n_train: int = 0
    n_val: int = 0
    n_test: int = 0
    train_seconds: float = 0.0
    backbone: str = ""
    model_dir: str = ""
    history: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class Predictor:
    """统一推理封装（保存后可按目录重新加载）。"""

    def __init__(
        self,
        model_type: str,
        model,
        tokenizer,
        text_type: str = "",
        max_len: int = 96,
        batch_size: int = 64,
        user_dict: list[str] | None = None,
        device: str | torch.device = "cpu",
    ):
        self.model_type = model_type
        self.model = model
        self.tokenizer = tokenizer  # LSTM: Vocab, BERT: HF tokenizer 或 CharTokenizer
        self.text_type = text_type
        self.max_len = max_len
        self.batch_size = batch_size
        self.user_dict = user_dict
        self.device = torch.device(device)
        self._word_tokenizer = ChineseTokenizer(user_dict=user_dict) if model_type == "lstm" else None
        self.model.to(self.device)
        self.model.eval()

    # ---------- LSTM ----------
    def _predict_lstm_logits(self, tokens_list: list[list[str]]) -> np.ndarray:
        vocab: Vocab = self.tokenizer
        ds = LSTMDataset(tokens_list, [0] * len(tokens_list), vocab, self.max_len)
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=False, collate_fn=lstm_collate)
        logits = []
        with torch.no_grad():
            for batch in loader:
                out = self.model(batch["input_ids"].to(self.device), batch["attention_mask"].to(self.device))
                logits.append(out.cpu().numpy())
        return np.concatenate(logits, axis=0) if logits else np.zeros((0, 3))

    # ---------- BERT ----------
    def _predict_bert_logits(self, texts: list[str]) -> np.ndarray:
        logits = []
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                chunk = texts[i: i + self.batch_size]
                enc = self.tokenizer(chunk, padding=True, truncation=True, max_length=self.max_len, return_tensors="pt")
                out = bert_forward(self.model, enc, self.device)
                logits.append(out.cpu().numpy())
        return np.concatenate(logits, axis=0) if logits else np.zeros((0, 3))

    def predict_logits(self, texts, tokens=None) -> np.ndarray:
        texts = ["" if t is None else str(t) for t in texts]
        if len(texts) == 0:
            return np.zeros((0, 3))
        if self.model_type == "lstm":
            if tokens is None:
                tokens = [self._word_tokenizer.cut(t) for t in texts]
            return self._predict_lstm_logits([list(t) for t in tokens])
        return self._predict_bert_logits(texts)

    def predict_proba(self, texts, tokens=None) -> np.ndarray:
        return softmax_np(self.predict_logits(texts, tokens))

    def predict(self, texts, tokens=None) -> np.ndarray:
        proba = self.predict_proba(texts, tokens)
        return proba.argmax(axis=1) if len(proba) else np.zeros((0,), dtype=int)

    # ---------- 持久化 ----------
    def save(self, out_dir: str | Path) -> str:
        out = ensure_dir(out_dir)
        meta = {
            "model_type": self.model_type,
            "text_type": self.text_type,
            "max_len": self.max_len,
            "user_dict": self.user_dict or [],
        }
        with open(out / "meta.json", "w", encoding="utf-8") as fh:
            json.dump(meta, fh, ensure_ascii=False, indent=2)
        if self.model_type == "lstm":
            torch.save(self.model.state_dict(), out / "model.pt")
            with open(out / "vocab.json", "w", encoding="utf-8") as fh:
                json.dump(self.tokenizer.to_dict(), fh, ensure_ascii=False)
        else:
            self.model.save_pretrained(out / "model")
            tok_dir = out / "tokenizer"
            ensure_dir(tok_dir)
            if hasattr(self.tokenizer, "save_pretrained"):
                self.tokenizer.save_pretrained(tok_dir)
            else:
                self.tokenizer.save(tok_dir)
        return str(out)

    @classmethod
    def load(cls, model_dir: str | Path, device: str = "cpu") -> "Predictor":
        d = Path(model_dir)
        with open(d / "meta.json", "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        if meta["model_type"] == "lstm":
            with open(d / "vocab.json", "r", encoding="utf-8") as fh:
                vocab = Vocab.from_dict(json.load(fh))
            state = torch.load(d / "model.pt", map_location="cpu", weights_only=True)
            # 从 state_dict 推断结构参数
            lstm_weight = state["lstm.weight_ih_l0"]
            emb_dim = int(lstm_weight.shape[1])
            hidden_dim = int(state["lstm.weight_hh_l0"].shape[1])
            # 层数：lstm.weight_ih_l0 / _l1 ...
            layer_ids = []
            for k in state:
                if k.startswith("lstm.weight_ih_l") and "_reverse" not in k:
                    tail = k.rsplit("_l", 1)[-1]
                    if tail.isdigit():
                        layer_ids.append(int(tail))
            num_layers = (max(layer_ids) + 1) if layer_ids else 1
            model = BiLSTMClassifier(len(vocab), emb_dim, hidden_dim, num_layers)
            model.load_state_dict(state)
            return cls("lstm", model, vocab, meta["text_type"], meta["max_len"], user_dict=meta["user_dict"], device=device)
        from transformers import AutoModelForSequenceClassification

        model = AutoModelForSequenceClassification.from_pretrained(d / "model")
        tok_dir = d / "tokenizer"
        if (tok_dir / "char_vocab.json").exists():
            tokenizer = CharTokenizer.load(tok_dir)
        else:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(tok_dir)
        return cls("bert", model, tokenizer, meta["text_type"], meta["max_len"], user_dict=meta["user_dict"], device=device)


# ---------------- BERT 构建（预训练优先，失败则小配置兜底） ----------------
def build_bert_and_tokenizer(texts: list[str], bert_cfg: dict):
    if bert_cfg.get("pretrained", True):
        try:
            model, tokenizer = load_pretrained_bert(
                bert_cfg.get("name", "uer/chinese_roberta_L-2_H-128"),
                num_labels=3,
                mirror=bert_cfg.get("mirror", "https://hf-mirror.com"),
            )
            return model, tokenizer, f"pretrained:{bert_cfg.get('name')}"
        except Exception as exc:  # pragma: no cover - 依赖网络
            logger.warning("预训练 BERT 加载失败（%s），改用本地小型 BERT 配置", type(exc).__name__)
    tok = CharTokenizer(texts)
    model = build_tiny_bert(tok.vocab_size, num_labels=3, max_position_embeddings=128)
    return model, tok, "tiny-bert"


def _subsample_max(df: pd.DataFrame, label_col: str, max_samples: int, seed: int) -> pd.DataFrame:
    if not max_samples or max_samples <= 0 or len(df) <= max_samples:
        return df
    frac = max_samples / len(df)
    parts = []
    for _, g in df.groupby(label_col):
        k = max(1, int(round(len(g) * frac)))
        parts.append(g.sample(n=min(k, len(g)), random_state=seed))
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)


# ---------------- LSTM 训练 ----------------
def train_lstm(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cfg: dict,
    out_dir: str | Path | None = None,
    text_type: str = "",
    label_col: str = "label",
) -> tuple[Predictor, ModelResult]:
    t0 = time.time()
    mcfg = cfg["models"]
    lcfg = mcfg["lstm"]
    seed = int(mcfg.get("seed", 42))
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    word_tok = make_tokenizer(cfg.get("preprocess") or {})
    user_dict = list(word_tok.user_words)

    train_df = ensure_token_column(train_df, word_tok)
    val_df = ensure_token_column(val_df, word_tok)
    test_df = ensure_token_column(test_df, word_tok)

    vocab = Vocab.build(train_df["tokens"].tolist(), min_freq=int(lcfg.get("min_freq", 1)), max_size=int(lcfg.get("max_vocab", 20000)))
    max_len = int(lcfg.get("max_len", 96))
    ds_train = LSTMDataset(train_df["tokens"].tolist(), train_df[label_col].tolist(), vocab, max_len)
    bs = int(lcfg.get("batch_size", 32))
    loader = DataLoader(ds_train, batch_size=bs, shuffle=True, collate_fn=lstm_collate)

    model = BiLSTMClassifier(
        len(vocab),
        emb_dim=int(lcfg.get("emb_dim", 128)),
        hidden_dim=int(lcfg.get("hidden_dim", 128)),
        num_layers=int(lcfg.get("num_layers", 2)),
        num_classes=3,
        dropout=float(lcfg.get("dropout", 0.3)),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lcfg.get("lr", 1e-3)))
    criterion = nn.CrossEntropyLoss()

    predictor = Predictor("lstm", model, vocab, text_type, max_len, int(mcfg.get("predict_batch_size", 64)), user_dict=user_dict, device=device)
    has_val = len(val_df) > 0
    y_val = val_df[label_col].astype(int).tolist() if has_val else []
    val_tokens = val_df["tokens"].tolist() if has_val else []

    best_state = copy.deepcopy(model.state_dict())
    best_score = -1.0
    history = []
    for epoch in range(int(lcfg.get("epochs", 6))):
        model.train()
        total_loss, n_correct, n_seen = 0.0, 0, 0
        for batch in loader:
            optimizer.zero_grad()
            logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            loss = criterion(logits, batch["labels"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(batch["labels"])
            n_correct += int((logits.argmax(dim=1).cpu() == batch["labels"]).sum())
            n_seen += len(batch["labels"])
        rec = {"epoch": epoch + 1, "loss": round(total_loss / max(1, n_seen), 4), "train_acc": round(n_correct / max(1, n_seen), 4)}
        if has_val:
            model.eval()
            val_pred = predictor.predict(texts=val_df.get("clean_text", val_df.get("text", pd.Series([""] * len(val_df)))).tolist(), tokens=val_tokens)
            val_acc = float((val_pred == np.asarray(y_val)).mean())
            rec["val_acc"] = round(val_acc, 4)
            if val_acc > best_score:
                best_score = val_acc
                best_state = copy.deepcopy(model.state_dict())
        history.append(rec)

    if has_val:
        model.load_state_dict(best_state)
    model.eval()
    predictor.model = model

    # 测试集评估
    y_test = test_df[label_col].astype(int).tolist()
    texts_test = test_df.get("clean_text", test_df.get("text", pd.Series([""] * len(test_df)))).tolist()
    test_pred = predictor.predict(texts=texts_test, tokens=test_df["tokens"].tolist()) if len(test_df) else np.zeros((0,), dtype=int)
    metrics = compute_metrics(y_test, test_pred) if len(test_df) else {"accuracy": 0.0, "macro_f1": 0.0, "weighted_f1": 0.0, "per_class": {}, "confusion_matrix": []}
    result = ModelResult(
        model_type="lstm",
        text_type=text_type,
        accuracy=metrics["accuracy"],
        macro_f1=metrics["macro_f1"],
        weighted_f1=metrics["weighted_f1"],
        per_class=metrics["per_class"],
        confusion_matrix=metrics["confusion_matrix"],
        n_train=int(len(train_df)),
        n_val=int(len(val_df)),
        n_test=int(len(test_df)),
        train_seconds=round(time.time() - t0, 2),
        backbone="BiLSTM-attention",
        history=history,
    )
    if out_dir is not None:
        result.model_dir = predictor.save(out_dir)
    return predictor, result


# ---------------- BERT 训练 ----------------
def train_bert(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cfg: dict,
    out_dir: str | Path | None = None,
    text_type: str = "",
    label_col: str = "label",
) -> tuple[Predictor, ModelResult]:
    t0 = time.time()
    mcfg = cfg["models"]
    bcfg = mcfg["bert"]
    seed = int(mcfg.get("seed", 42))
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    text_col = "clean_text" if "clean_text" in train_df.columns else "text"
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    max_samples = int(bcfg.get("max_samples", 0) or 0)
    if max_samples:
        train_df = _subsample_max(train_df, label_col, max_samples, seed)

    train_texts = train_df[text_col].fillna("").astype(str).tolist()
    model, tokenizer, backbone = build_bert_and_tokenizer(train_texts, bcfg)
    model.to(device)
    max_len = int(bcfg.get("max_len", 64))
    bs = int(bcfg.get("batch_size", 16))
    collate = functools.partial(_bert_collate, tokenizer=tokenizer, max_len=max_len)
    train_loader = DataLoader(BertDataset(train_texts, train_df[label_col].tolist()), batch_size=bs, shuffle=True, collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(bcfg.get("lr", 1e-4)), weight_decay=float(bcfg.get("weight_decay", 0.01)))
    epochs = int(bcfg.get("epochs", 2))

    predictor = Predictor("bert", model, tokenizer, text_type, max_len, int(mcfg.get("predict_batch_size", 64)), device=device)
    has_val = len(val_df) > 0
    val_texts = val_df[text_col].fillna("").astype(str).tolist() if has_val else []
    y_val = val_df[label_col].astype(int).tolist() if has_val else []
    best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
    best_score = -1.0
    history = []
    for epoch in range(epochs):
        model.train()
        total_loss, n_correct, n_seen = 0.0, 0, 0
        for batch in train_loader:
            labels = batch.pop("labels").to(device)
            optimizer.zero_grad()
            logits = bert_forward(model, batch, device)
            loss = nn.functional.cross_entropy(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(labels)
            n_correct += int((logits.argmax(dim=1).cpu() == labels.cpu()).sum())
            n_seen += len(labels)
        rec = {"epoch": epoch + 1, "loss": round(total_loss / max(1, n_seen), 4), "train_acc": round(n_correct / max(1, n_seen), 4)}
        if has_val:
            model.eval()
            val_pred = predictor._predict_bert_logits(val_texts).argmax(axis=1)
            val_acc = float((val_pred == np.asarray(y_val)).mean())
            rec["val_acc"] = round(val_acc, 4)
            if val_acc > best_score:
                best_score = val_acc
                best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
        history.append(rec)

    if has_val and best_score >= 0:
        model.load_state_dict(best_state)
    model.to(device)
    model.eval()
    predictor.model = model

    test_texts = test_df[text_col].fillna("").astype(str).tolist() if len(test_df) else []
    y_test = test_df[label_col].astype(int).tolist() if len(test_df) else []
    test_pred = predictor.predict(test_texts) if len(test_df) else np.zeros((0,), dtype=int)
    metrics = compute_metrics(y_test, test_pred) if len(test_df) else {"accuracy": 0.0, "macro_f1": 0.0, "weighted_f1": 0.0, "per_class": {}, "confusion_matrix": []}
    result = ModelResult(
        model_type="bert",
        text_type=text_type,
        accuracy=metrics["accuracy"],
        macro_f1=metrics["macro_f1"],
        weighted_f1=metrics["weighted_f1"],
        per_class=metrics["per_class"],
        confusion_matrix=metrics["confusion_matrix"],
        n_train=int(len(train_df)),
        n_val=int(len(val_df)),
        n_test=int(len(test_df)),
        train_seconds=round(time.time() - t0, 2),
        backbone=backbone,
        history=history,
    )
    if out_dir is not None:
        result.model_dir = predictor.save(out_dir)
    return predictor, result


def _bert_collate(batch: list[dict], tokenizer, max_len: int) -> dict:
    texts = [b["text"] for b in batch]
    labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)
    enc = tokenizer(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    enc = dict(enc)
    enc["labels"] = labels
    return enc


# ---------------- 对 DataFrame 全量预测 ----------------
def predict_dataframe(predictor: Predictor, df: pd.DataFrame, batch_size: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    if len(df) == 0:
        return np.zeros((0, 3)), np.zeros((0,), dtype=int)
    old_bs = predictor.batch_size
    if batch_size:
        predictor.batch_size = batch_size
    text_col = "clean_text" if "clean_text" in df.columns else "text"
    texts = df[text_col].fillna("").astype(str).tolist()
    tokens = df["tokens"].tolist() if "tokens" in df.columns else None
    try:
        proba = predictor.predict_proba(texts, tokens=tokens)
    finally:
        predictor.batch_size = old_bs
    return proba, proba.argmax(axis=1)


def run_training_suite(
    labeled_df: pd.DataFrame,
    cfg: dict,
    output_dir: str | Path,
    model_types: tuple[str, ...] = ("bert", "lstm"),
    label_col: str = "label",
) -> tuple[pd.DataFrame, dict]:
    """对 评论/弹幕 分别训练 BERT 与 LSTM，生成对比表（表 1），并用最优模型给全量数据打预测标签。

    返回 (带 pred_label / sentiment_label 的 DataFrame, 摘要 dict)。
    """
    out_root = Path(output_dir)
    metrics_dir = ensure_dir(out_root / "metrics")
    tables_dir = ensure_dir(out_root / "tables")
    models_dir = ensure_dir(out_root / "models")
    mcfg = cfg["models"]
    seed = int(mcfg.get("seed", 42))

    df = labeled_df.reset_index(drop=True).copy()
    if "id" not in df.columns:
        df["id"] = range(len(df))
    for col in ["bert_pred", "lstm_pred", "pred_label"]:
        df[col] = np.nan
    df["pred_proba"] = np.nan
    df["pred_model"] = ""

    results: list[ModelResult] = []
    main_models: dict[str, str] = {}
    table_rows: dict[str, dict[str, str]] = {}

    text_types = [t for t in ["danmaku", "comment"] if (df["type"] == t).sum() >= 10]
    for text_type in text_types:
        sub = df[df["type"] == text_type].copy()
        train_df, val_df, test_df = split_dataframe(sub, label_col=label_col, test_size=float(mcfg.get("test_size", 0.2)), val_size=float(mcfg.get("val_size", 0.1)), seed=seed)
        if len(test_df) == 0:
            continue
        predictions: dict[str, np.ndarray] = {}
        proba_map: dict[str, np.ndarray] = {}
        for mtype in model_types:
            out_dir = models_dir / f"{mtype}_{text_type}"
            try:
                if mtype == "bert":
                    # 预训练模型只应完整评估一次；为保证对比公平且可复现，直接训练
                    predictor, res = train_bert(train_df, val_df, test_df, cfg, out_dir, text_type=text_type, label_col=label_col)
                else:
                    predictor, res = train_lstm(train_df, val_df, test_df, cfg, out_dir, text_type=text_type, label_col=label_col)
            except Exception as exc:  # 记录失败但保留另一个模型结果
                logger.exception("训练 %s/%s 失败: %s", mtype, text_type, exc)
                table_rows.setdefault(text_type, {})[mtype] = "失败"
                continue
            results.append(res)
            with open(metrics_dir / f"{mtype}_{text_type}_metrics.json", "w", encoding="utf-8") as fh:
                json.dump(res.to_dict(), fh, ensure_ascii=False, indent=2)
            proba, pred = predict_dataframe(predictor, sub)
            proba_map[mtype] = proba
            predictions[mtype] = pred
            table_rows.setdefault(text_type, {})[mtype] = f"{res.accuracy * 100:.1f}%"

        if not predictions:
            continue
        choice = mcfg.get("main_model", "auto")
        if choice == "auto" or choice not in predictions:
            # 取准确率更高者；持平优先 BERT
            rank = {r.model_type: r.accuracy for r in results if r.text_type == text_type}
            choice = max(rank.items(), key=lambda kv: (kv[1], kv[0] == "bert"))[0]
        main_models[text_type] = choice
        for mtype, pred in predictions.items():
            df.loc[sub.index, f"{mtype}_pred"] = pred
        df.loc[sub.index, "pred_label"] = predictions[choice]
        df.loc[sub.index, "pred_proba"] = [float(proba_map[choice][i].max()) for i in range(len(sub))]
        df.loc[sub.index, "pred_model"] = f"{choice}_{text_type}"

    df["pred_label"] = df["pred_label"].fillna(df[label_col]).astype(int)
    df["sentiment_label"] = df["pred_label"].astype(int)
    df["sentiment_name"] = df["sentiment_label"].map(LABEL_NAMES)

    # 表 1：模型对比表（行：弹幕/评论；列：Bert/LSTM）
    rows = []
    for text_type in text_types:
        if text_type not in table_rows:
            continue
        r = table_rows[text_type]
        rows.append(
            {
                "数据": TEXT_TYPE_NAMES.get(text_type, text_type),
                "Bert": r.get("bert", "-"),
                "LSTM": r.get("lstm", "-"),
                "选用模型": main_models.get(text_type, ""),
                "样本量": int((df["type"] == text_type).sum()),
            }
        )
    table1 = pd.DataFrame(rows)
    table1_path = tables_dir / "table1_model_comparison.csv"
    table1.to_csv(table1_path, index=False, encoding="utf-8-sig")
    with open(metrics_dir / "table1_model_comparison.json", "w", encoding="utf-8") as fh:
        json.dump(table_rows, fh, ensure_ascii=False, indent=2)

    summary = {
        "table1_path": str(table1_path),
        "main_models": main_models,
        "results": [r.to_dict() for r in results],
    }
    return df, summary
