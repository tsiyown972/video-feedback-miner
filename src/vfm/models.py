"""模型定义：BiLSTM（注意力池化）与 BERT（预训练/本地小配置兜底）。"""
from __future__ import annotations

import os
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn


class BiLSTMClassifier(nn.Module):
    """Embedding → BiLSTM → 注意力池化 → 全连接。"""

    def __init__(
        self,
        vocab_size: int,
        emb_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_classes: int = 3,
        dropout: float = 0.3,
        padding_idx: int = 0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=padding_idx)
        self.lstm = nn.LSTM(
            emb_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attn = nn.Linear(hidden_dim * 2, 1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        emb = self.embedding(input_ids)
        out, _ = self.lstm(emb)  # [B, L, 2H]
        if attention_mask is None:
            attention_mask = (input_ids != self.embedding.padding_idx).long()
        scores = self.attn(out).squeeze(-1)  # [B, L]
        scores = scores.masked_fill(attention_mask == 0, -1e9)
        weights = torch.softmax(scores, dim=1)  # [B, L]
        pooled = torch.sum(out * weights.unsqueeze(-1), dim=1)
        logits = self.fc(self.dropout(pooled))
        return logits


class CharTokenizer:
    """无预训练权重时的字符级 BERT 分词器兜底，接口对齐 HF tokenizer。"""

    def __init__(self, texts: Sequence[str], max_vocab: int = 4000):
        chars: dict[str, int] = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3}
        for text in texts:
            for ch in str(text):
                if ch not in chars and len(chars) < max_vocab:
                    chars[ch] = len(chars)
        self.vocab = chars
        self.vocab_size = len(chars)
        self.pad_token_id = 0
        self.cls_token_id = 2
        self.sep_token_id = 3

    def __len__(self) -> int:
        return self.vocab_size

    def encode(self, text: str, max_len: int = 64) -> list[int]:
        ids = [self.cls_token_id]
        for ch in str(text):
            ids.append(self.vocab.get(ch, 1))
            if len(ids) >= max_len - 1:
                break
        ids.append(self.sep_token_id)
        return ids[:max_len]

    def __call__(self, texts, padding=True, truncation=True, max_length=64, return_tensors="pt"):
        if isinstance(texts, str):
            texts = [texts]
        seqs = [self.encode(t, max_length) for t in texts]
        if padding:
            longest = max(len(s) for s in seqs)
            ids = [s + [self.pad_token_id] * (longest - len(s)) for s in seqs]
            mask = [[1] * len(s) + [0] * (longest - len(s)) for s in seqs]
        else:
            ids = seqs
            mask = [[1] * len(s) for s in seqs]
        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor(ids, dtype=torch.long),
                "attention_mask": torch.tensor(mask, dtype=torch.long),
            }
        return {"input_ids": ids, "attention_mask": mask}

    def save(self, path) -> None:
        import json
        from pathlib import Path

        Path(path).mkdir(parents=True, exist_ok=True)
        with open(Path(path) / "char_vocab.json", "w", encoding="utf-8") as fh:
            json.dump(self.vocab, fh, ensure_ascii=False)

    @classmethod
    def load(cls, path) -> "CharTokenizer":
        import json
        from pathlib import Path

        with open(Path(path) / "char_vocab.json", "r", encoding="utf-8") as fh:
            vocab = json.load(fh)
        obj = cls.__new__(cls)
        obj.vocab = vocab
        obj.vocab_size = len(vocab)
        obj.pad_token_id = 0
        obj.cls_token_id = 2
        obj.sep_token_id = 3
        return obj


def build_tiny_bert(vocab_size: int = 4000, num_labels: int = 3, max_position_embeddings: int = 128):
    """本地小型 BERT（与 BERT 同架构：Transformer Encoder + 分类头）。"""
    from transformers import BertConfig, BertForSequenceClassification

    config = BertConfig(
        vocab_size=vocab_size,
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=256,
        max_position_embeddings=max_position_embeddings,
        type_vocab_size=2,
        num_labels=num_labels,
        pad_token_id=0,
    )
    return BertForSequenceClassification(config)


def load_pretrained_bert(
    name: str,
    num_labels: int = 3,
    mirror: str = "https://hf-mirror.com",
):
    """尝试从镜像站加载预训练中文 BERT；失败抛出异常由调用方兜底。"""
    if mirror:
        os.environ.setdefault("HF_ENDPOINT", mirror)
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    # 优先读本地缓存，避免镜像站限流（429）拖慢或阻断训练
    try:
        tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=num_labels, local_files_only=True)
        return model, tokenizer
    except Exception:
        pass
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=num_labels)
    return model, tokenizer


def bert_forward(model, batch: dict, device: torch.device) -> torch.Tensor:
    """兼容带/不带 token_type_ids 的 tokenizer 输出，返回 logits。"""
    kwargs = {"input_ids": batch["input_ids"].to(device), "attention_mask": batch["attention_mask"].to(device)}
    if "token_type_ids" in batch:
        kwargs["token_type_ids"] = batch["token_type_ids"].to(device)
    out = model(**kwargs)
    return out.logits if hasattr(out, "logits") else out["logits"]


def softmax_np(logits: np.ndarray) -> np.ndarray:
    x = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)
