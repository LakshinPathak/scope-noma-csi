"""Compact neural planners used in the SCOPE-NOMA experiments."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import math
import numpy as np
import torch
from torch import nn

from scope_core import SimConfig, cached_matchings

VOCAB_SIZE = 280
PAD = 0
BOS = 1
SEP = 2
EOS = 3
H_BASE = 10
R_BASE = 30
E_BASE = 40
PREV_BASE = 50
MATCH_BASE = 160
ORI0 = 270
ORI1 = 271
NO_PREV = 272


def quantize_channels(channels: np.ndarray) -> np.ndarray:
    db = 10.0 * np.log10(np.maximum(channels, 1e-6))
    edges = np.linspace(-15.0, 18.0, 17)
    return np.clip(np.digitize(db, edges) - 1, 0, 15)


def quantize_rate(r: np.ndarray) -> np.ndarray:
    levels = np.array([0.35, 0.50, 0.65, 0.80])
    return np.argmin(np.abs(r[:, None] - levels[None, :]), axis=1)


def quantize_energy(e: np.ndarray) -> np.ndarray:
    levels = np.array([0.08, 0.12, 0.16, 0.20])
    return np.argmin(np.abs(e[:, None] - levels[None, :]), axis=1)


def encode_prefix(
    channels: np.ndarray,
    r_min: np.ndarray,
    e_min: np.ndarray,
    prev_id: int,
    cfg: SimConfig,
) -> List[int]:
    hb = quantize_channels(channels)
    rb = quantize_rate(r_min)
    eb = quantize_energy(e_min)
    tokens: List[int] = [BOS]
    for k in range(cfg.users):
        tokens.extend([H_BASE + int(hb[k]), R_BASE + int(rb[k]), E_BASE + int(eb[k])])
    tokens.append(NO_PREV if prev_id < 0 else PREV_BASE + int(prev_id))
    tokens.append(SEP)
    return tokens


def encode_target(matching_id: int, orientations: Sequence[int]) -> List[int]:
    return [MATCH_BASE + int(matching_id)] + [ORI1 if int(o) else ORI0 for o in orientations] + [EOS]


def continuous_features(
    channels: np.ndarray,
    r_min: np.ndarray,
    e_min: np.ndarray,
    prev_id: int,
    cfg: SimConfig,
) -> np.ndarray:
    log_h = np.log(np.maximum(channels, 1e-6))
    log_h = np.clip((log_h + 4.0) / 8.0, 0.0, 1.0)
    r = (r_min - 0.35) / 0.45
    e = (e_min - 0.08) / 0.12
    prev = np.zeros(len(cached_matchings(cfg.users)), dtype=np.float32)
    if prev_id >= 0:
        prev[prev_id] = 1.0
    return np.concatenate([log_h, r, e, prev]).astype(np.float32)


class CausalBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_mult: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_mult * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_mult * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        y = self.ln1(x)
        y, _ = self.attn(y, y, y, attn_mask=mask, need_weights=False)
        x = x + y
        x = x + self.ff(self.ln2(x))
        return x


class TinyStructuredSLM(nn.Module):
    """Autoregressive domain SLM for structured SIC-graph tokens."""
    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        max_len: int = 40,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        ff_mult: int = 4,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.max_len = max_len
        self.token = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList(
            [CausalBlock(d_model, n_heads, ff_mult, dropout) for _ in range(n_layers)]
        )
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.token.weight

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        b, t = tokens.shape
        pos = torch.arange(t, device=tokens.device)
        x = self.token(tokens) + self.pos(pos)[None, :, :]
        mask = torch.full((t, t), float("-inf"), device=tokens.device)
        mask = torch.triu(mask, diagonal=1)
        for block in self.blocks:
            x = block(x, mask)
        return self.head(self.ln(x))

    @torch.no_grad()
    def rank_graphs(
        self,
        prefix: Sequence[int],
        top_m: int,
        n_matchings: int,
        n_pairs: int,
        device: torch.device,
    ) -> List[Tuple[int, Tuple[int, ...], float]]:
        """Rank graph templates and decode SIC bits in a batched autoregressive pass."""
        self.eval()
        x = torch.tensor(prefix, dtype=torch.long, device=device)[None, :]
        logits = self(x)[0, -1, MATCH_BASE : MATCH_BASE + n_matchings]
        values, indices = torch.topk(logits, k=min(top_m, n_matchings))
        mids = indices.tolist()
        scores = values.tolist()

        # All top-M candidates have the same sequence length. Decode one SIC bit
        # for every candidate in parallel at each autoregressive step.
        seqs = [list(prefix) + [MATCH_BASE + int(idx)] for idx in mids]
        orientations: List[List[int]] = [[] for _ in mids]
        ori_tokens = torch.tensor([ORI0, ORI1], device=device)
        for _ in range(n_pairs):
            xt = torch.tensor(seqs, dtype=torch.long, device=device)
            next_logits = self(xt)[:, -1, :][:, ori_tokens]
            bits = torch.argmax(next_logits, dim=1).tolist()
            for j, bit in enumerate(bits):
                bit = int(bit)
                orientations[j].append(bit)
                seqs[j].append(ORI1 if bit else ORI0)

        return [
            (int(mid), tuple(orientations[j]), float(scores[j]))
            for j, mid in enumerate(mids)
        ]



class UserAttentionPlanner(nn.Module):
    """ASOPA-inspired attention classifier adapted to the fixed 8-user graph set."""
    def __init__(self, cfg: SimConfig, d_model: int = 64, n_heads: int = 4, n_layers: int = 2):
        super().__init__()
        self.cfg = cfg
        self.user_embed = nn.Linear(3, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=4*d_model,
            dropout=0.05, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.prev_embed = nn.Embedding(len(cached_matchings(cfg.users)) + 1, d_model)
        self.match_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, len(cached_matchings(cfg.users))))

    def forward(self, users: torch.Tensor, prev_ids: torch.Tensor) -> torch.Tensor:
        x = self.encoder(self.user_embed(users))
        pooled = x.mean(dim=1) + self.prev_embed(prev_ids)
        return self.match_head(pooled)


class FittedQPlanner(nn.Module):
    """Value-based DQN-style controller fitted to per-action utilities."""
    def __init__(self, input_dim: int, actions: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 192), nn.ReLU(),
            nn.Linear(192, actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
