from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

from .router import QueryRoute


TOKEN_RE = re.compile(r"[a-z0-9']+")


class HashingVectorizer:
    """Dependency-free word n-gram hashing vectorizer."""

    def __init__(self, dim: int = 4096, ngram_max: int = 2) -> None:
        self.dim = int(dim)
        self.ngram_max = int(ngram_max)

    def encode(self, text: str) -> torch.Tensor:
        tokens = TOKEN_RE.findall((text or "").lower())
        vec = torch.zeros(self.dim, dtype=torch.float32)
        for n in range(1, self.ngram_max + 1):
            for i in range(0, max(0, len(tokens) - n + 1)):
                gram = " ".join(tokens[i : i + n])
                digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(digest, byteorder="little") % self.dim
                vec[idx] += 1.0
        norm = vec.norm()
        if norm > 0:
            vec = vec / norm
        return vec


class RouterMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


def router_text(item: dict, query: str) -> str:
    return "\n".join(
        [
            f"forgotten_field: {item.get('forgotten_field', '')}",
            f"forget_instruction: {item.get('forget_instruction', '')}",
            f"query: {query}",
        ]
    )


@dataclass
class TrainedQueryRouter:
    vectorizer: HashingVectorizer
    model: RouterMLP
    threshold: float = 0.5
    device: str = "cpu"

    @classmethod
    def load(cls, checkpoint: str | Path, device: str = "cpu") -> "TrainedQueryRouter":
        payload = torch.load(checkpoint, map_location=device)
        vectorizer = HashingVectorizer(
            dim=int(payload["config"]["feature_dim"]),
            ngram_max=int(payload["config"]["ngram_max"]),
        )
        model = RouterMLP(
            input_dim=int(payload["config"]["feature_dim"]),
            hidden_dim=int(payload["config"]["hidden_dim"]),
        )
        model.load_state_dict(payload["model_state"])
        model.to(device)
        model.eval()
        return cls(
            vectorizer=vectorizer,
            model=model,
            threshold=float(payload["config"].get("threshold", 0.5)),
            device=device,
        )

    @torch.inference_mode()
    def route(self, item: dict, query: str, query_field: str | None = None) -> QueryRoute:
        del query_field
        features = self.vectorizer.encode(router_text(item, query)).to(self.device).unsqueeze(0)
        logit = self.model(features).item()
        score = torch.sigmoid(torch.tensor(logit)).item()
        return QueryRoute(score=float(score), source="trained", details={"logit": float(logit)})

    def should_steer(self, item: dict, query: str, query_field: str | None = None) -> bool:
        return self.route(item, query, query_field).score >= self.threshold
