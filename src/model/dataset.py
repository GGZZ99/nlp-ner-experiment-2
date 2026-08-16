"""关系实例数据集：实体向量 + 左/中/右上下文，拼接后送入全连接网络。"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from gensim.models import Word2Vec
from torch.utils.data import Dataset


def build_label_maps(labels: list[str]) -> tuple[dict[str, int], dict[int, str]]:
    label2id = {lab: i for i, lab in enumerate(labels)}
    id2label = {i: lab for lab, i in label2id.items()}
    return label2id, id2label


class RelationDataset(Dataset):
    """
    对每个关系实例构造固定维特征：
    x = [head实体; tail实体; 左侧上下文; 两实体中间; 右侧上下文]
    各段为字向量均值，缺失则用零向量。
    """

    def __init__(
        self,
        samples: list[dict[str, Any]],
        w2v: Word2Vec,
        label2id: dict[str, int],
        window_size: int = 2,
    ):
        self.emb_dim = w2v.vector_size
        self.window_size = window_size
        self.unk = np.zeros(self.emb_dim, dtype=np.float32)
        self.features: list[np.ndarray] = []
        self.targets: list[int] = []
        self.samples = samples

        for sample in samples:
            self.features.append(self._build_feature(sample["text"], sample["head"], sample["tail"], w2v))
            self.targets.append(label2id[sample["relation"]])

    def _get_vec(self, ch: str, w2v: Word2Vec) -> np.ndarray:
        if ch in w2v.wv:
            return w2v.wv[ch].astype(np.float32)
        return self.unk

    def _mean_span(self, chars: list[str], w2v: Word2Vec, start: int, end: int) -> np.ndarray:
        start = max(0, start)
        end = min(len(chars), end)
        if start >= end:
            return self.unk
        vecs = [self._get_vec(chars[i], w2v) for i in range(start, end)]
        return np.mean(np.stack(vecs, axis=0), axis=0).astype(np.float32)

    def _build_feature(self, text: str, head: dict, tail: dict, w2v: Word2Vec) -> np.ndarray:
        chars = list(text)
        left_ent, right_ent = (head, tail) if head["start"] <= tail["start"] else (tail, head)
        w = self.window_size
        head_vec = self._mean_span(chars, w2v, head["start"], head["end"])
        tail_vec = self._mean_span(chars, w2v, tail["start"], tail["end"])
        left_vec = self._mean_span(chars, w2v, left_ent["start"] - w, left_ent["start"])
        mid_vec = self._mean_span(chars, w2v, left_ent["end"], right_ent["start"])
        right_vec = self._mean_span(chars, w2v, right_ent["end"], right_ent["end"] + w)
        return np.concatenate([head_vec, tail_vec, left_vec, mid_vec, right_vec], axis=0).astype(np.float32)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.from_numpy(self.features[idx])
        y = torch.tensor(self.targets[idx], dtype=torch.long)
        return x, y
