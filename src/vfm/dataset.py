"""数据集构建：词表、编码、分层划分、Dataset（LSTM 词序列 / BERT 文本）。"""
from __future__ import annotations

from collections import Counter
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
PAD_ID = 0
UNK_ID = 1


class Vocab:
    """LSTM 词表：正向编码 + 截断/填充。"""

    def __init__(self, stoi: dict[str, int] | None = None):
        self.stoi: dict[str, int] = stoi or {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID}
        self.itos: list[str] = [None] * len(self.stoi)  # type: ignore[list-item]
        for tok, idx in self.stoi.items():
            if idx >= len(self.itos):
                self.itos.extend([None] * (idx + 1 - len(self.itos)))  # type: ignore[list-item]
            self.itos[idx] = tok

    def __len__(self) -> int:
        return len(self.stoi)

    def __contains__(self, token: str) -> bool:
        return token in self.stoi

    @classmethod
    def build(cls, token_lists: Iterable[Sequence[str]], min_freq: int = 1, max_size: int = 20000) -> "Vocab":
        counter: Counter[str] = Counter()
        for toks in token_lists:
            counter.update(toks)
        stoi = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID}
        for tok, freq in sorted(counter.items(), key=lambda x: (-x[1], x[0])):
            if freq < min_freq:
                continue
            if len(stoi) >= max_size:
                break
            stoi[tok] = len(stoi)
        return cls(stoi)

    def encode(self, tokens: Sequence[str], max_len: int = 96) -> list[int]:
        ids = [self.stoi.get(t, UNK_ID) for t in tokens][:max_len]
        return ids

    def to_dict(self) -> dict:
        return {"stoi": dict(self.stoi)}

    @classmethod
    def from_dict(cls, d: dict) -> "Vocab":
        return cls(d["stoi"])


def pad_sequences(seqs: Sequence[Sequence[int]], max_len: int | None = None, pad_value: int = PAD_ID) -> torch.Tensor:
    """按 batch 最长序列（或 max_len）右填充，返回 LongTensor [B, L]。"""
    if len(seqs) == 0:
        return torch.zeros((0, max_len or 0), dtype=torch.long)
    longest = max(len(s) for s in seqs)
    length = min(longest, max_len) if max_len is not None else longest
    out = torch.full((len(seqs), length), pad_value, dtype=torch.long)
    for i, s in enumerate(seqs):
        s = s[:length]
        if s:
            out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return out


class LSTMDataset(Dataset):
    """词序列分类数据集。"""

    def __init__(self, token_lists: Sequence[Sequence[str]], labels: Sequence[int], vocab: Vocab, max_len: int = 96):
        self.token_lists = [list(t) for t in token_lists]
        self.labels = [int(y) for y in labels]
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        ids = self.vocab.encode(self.token_lists[idx], self.max_len)
        if not ids:
            ids = [UNK_ID]
        return {"input_ids": torch.tensor(ids, dtype=torch.long), "label": torch.tensor(self.labels[idx], dtype=torch.long)}


def lstm_collate(batch: list[dict], pad_id: int = PAD_ID) -> dict:
    input_ids = pad_sequences([b["input_ids"].tolist() for b in batch], pad_value=pad_id)
    attention_mask = (input_ids != pad_id).long()
    labels = torch.stack([b["label"] for b in batch])
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


class BertDataset(Dataset):
    """原始文本分类数据集，返回 (text, label)。"""

    def __init__(self, texts: Sequence[str], labels: Sequence[int]):
        self.texts = [str(t) if t is not None else "" for t in texts]
        self.labels = [int(y) for y in labels]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return {"text": self.texts[idx], "label": self.labels[idx]}


def split_dataframe(
    df: pd.DataFrame,
    label_col: str = "label",
    test_size: float = 0.2,
    val_size: float = 0.1,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """分层划分 train/val/test。样本太少无法分层时自动退化为普通随机划分。"""
    df = df.reset_index(drop=True)
    n = len(df)
    if n < 6:
        n_val = max(1, int(round(n * val_size))) if n >= 3 else 0
        n_test = max(1, int(round(n * test_size))) if n >= 2 and n - n_val >= 1 else 0
        test = df.iloc[n - n_test:] if n_test else df.iloc[0:0]
        val = df.iloc[n - n_test - n_val: n - n_test] if n_val else df.iloc[0:0]
        train = df.iloc[: n - n_test - n_val]
        return train.copy(), val.copy(), test.copy()

    def _split(a: pd.DataFrame, size: float):
        counts = a[label_col].value_counts()
        strat = a[label_col] if (len(counts) > 1 and counts.min() >= 2 and int(len(a) * size) >= len(counts)) else None
        try:
            return train_test_split(a, test_size=size, random_state=seed, stratify=strat)
        except ValueError:
            return train_test_split(a, test_size=size, random_state=seed, stratify=None)

    train_full, test = _split(df, test_size)
    if len(train_full) >= 4 and val_size > 0:
        train, val = _split(train_full, val_size)
    else:
        train, val = train_full, df.iloc[0:0]
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def ensure_token_column(df: pd.DataFrame, tokenizer) -> pd.DataFrame:
    """确保 DataFrame 含 tokens 列（list[str]）。"""
    out = df.copy()
    if "tokens" not in out.columns:
        col = "clean_text" if "clean_text" in out.columns else "text"
        out["tokens"] = out[col].fillna("").astype(str).map(tokenizer.cut)
    return out
