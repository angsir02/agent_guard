"""向量编码（复用 transformers，不引 sentence-transformers）。

数据集是英文的（NVIDIA Nemotron 原版），所以默认用英文小模型：
同一个语义空间里，攻击文本和工具描述的相似度才有意义。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


class Embedder:
    def __init__(self, model_dir: str | Path, device: str = "auto", max_length: int = 256):
        self.model_dir = Path(model_dir)
        if not self.model_dir.exists():
            raise FileNotFoundError(
                f"向量模型不存在: {self.model_dir}（先跑 scripts/fetch_model.py）")
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") \
            if device == "auto" else device
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        self.model = AutoModel.from_pretrained(str(self.model_dir)).to(self.device).eval()
        self.max_length = max_length
        self.dim = int(self.model.config.hidden_size)

    @torch.no_grad()
    def encode(self, texts: list[str], batch_size: int = 32,
               progress: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs: list[np.ndarray] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            enc = self.tokenizer(batch, padding=True, truncation=True,
                                 max_length=self.max_length,
                                 return_tensors="pt").to(self.device)
            out = self.model(**enc).last_hidden_state[:, 0]     # BGE 用 CLS
            vecs.append(F.normalize(out, p=2, dim=-1).cpu().float().numpy())
            if progress and len(texts) > 64:
                print(f"  embed {min(i + batch_size, len(texts))}/{len(texts)}", end="\r")
        if progress and len(texts) > 64:
            print()
        return np.vstack(vecs)

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]
