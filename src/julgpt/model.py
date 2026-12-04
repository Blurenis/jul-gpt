"""A small decoder-only GPT built from PyTorch layers and tensor operations."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int
    context_length: int = 256
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 4
    dropout: float = 0.1
    tie_weights: bool = True

    def __post_init__(self):
        if min(self.vocab_size, self.d_model, self.n_heads, self.n_layers) < 1:
            raise ValueError("Vocabulary size, width, head count and depth must be positive.")
        if self.context_length < 2 or self.d_model % self.n_heads:
            raise ValueError("Context must be >= 2 and width must be divisible by head count.")
        if not 0 <= self.dropout < 1:
            raise ValueError("Dropout must be in [0, 1).")


class CausalAttention(nn.Module):
    """Project Q, K, V jointly; each head attends only to earlier or equal positions."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model)
        self.output = nn.Linear(config.d_model, config.d_model)
        self.dropout = nn.Dropout(config.dropout)
        allowed = torch.ones(config.context_length, config.context_length, dtype=torch.bool).tril()
        self.register_buffer("allowed", allowed, persistent=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        batch, length, width = hidden.shape
        head_width = width // self.n_heads
        projected = self.qkv(hidden).view(batch, length, 3, self.n_heads, head_width)
        query, key, value = projected.permute(2, 0, 3, 1, 4).unbind(0)
        scores = (query @ key.transpose(-2, -1)) / math.sqrt(head_width)
        scores = scores.masked_fill(~self.allowed[:length, :length], float("-inf"))
        probabilities = self.dropout(scores.softmax(dim=-1))
        combined = (probabilities @ value).transpose(1, 2).reshape(batch, length, width)
        return self.output(combined)


class DecoderBlock(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.d_model)
        self.attention = CausalAttention(config)
        self.mlp_norm = nn.LayerNorm(config.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(config.d_model, 4 * config.d_model),
            nn.GELU(),
            nn.Linear(4 * config.d_model, config.d_model),
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        hidden = hidden + self.dropout(self.attention(self.attention_norm(hidden)))
        return hidden + self.dropout(self.mlp(self.mlp_norm(hidden)))


class GPT(nn.Module):
    """Input shape [batch, length]; output logits [batch, length, vocabulary]."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.tokens = nn.Embedding(config.vocab_size, config.d_model)
        self.positions = nn.Embedding(config.context_length, config.d_model)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.Sequential(*(DecoderBlock(config) for _ in range(config.n_layers)))
        self.final_norm = nn.LayerNorm(config.d_model)
        self.output = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.apply(self._initialize)
        if config.tie_weights:
            self.output.weight = self.tokens.weight

    @staticmethod
    def _initialize(module: nn.Module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    @property
    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        if ids.ndim != 2 or not 1 <= ids.shape[1] <= self.config.context_length:
            raise ValueError("Expected token IDs of shape [batch, 1..context_length].")
        positions = torch.arange(ids.shape[1], device=ids.device)
        hidden = self.dropout(self.tokens(ids) + self.positions(positions))
        return self.output(self.final_norm(self.blocks(hidden)))


def summed_nll(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Cross entropy in nats, summed over targets other than the ignore index -100."""
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-100, reduction="sum")
