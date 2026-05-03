from __future__ import annotations

import torch
from torch import nn


class GenerativeTransformer(nn.Module):
    """轻量版 GRID/TIGER 风格自回归骨架。

    说明：
    - 每个层级独立一个分类头，便于适配不同 codebook 宽度。
    - 输入侧通过 token offset 区分各层 token。
    - 额外的位置编码和时间 bucket 编码用于吸收时序信号。
    """

    def __init__(
        self,
        layer_sizes: list[int],
        d_model: int,
        n_heads: int,
        n_layers: int,
        max_len: int,
        pad_id: int,
    ) -> None:
        super().__init__()
        self.layer_sizes = layer_sizes
        self.pad_id = pad_id
        self.codebooks = len(layer_sizes)
        self.vocab_size = 2 + sum(layer_sizes)
        self.token_offsets = [2]
        for size in layer_sizes[:-1]:
            self.token_offsets.append(self.token_offsets[-1] + size)

        self.token_emb = nn.Embedding(self.vocab_size, d_model, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.time_emb = nn.Embedding(8, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.heads = nn.ModuleList([nn.Linear(d_model, size) for size in layer_sizes])

    def forward(self, tokens: torch.Tensor, time_buckets: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = tokens.shape
        pos = torch.arange(seq_len, device=tokens.device).unsqueeze(0).expand(bsz, -1)
        x = self.token_emb(tokens) + self.pos_emb(pos) + self.time_emb(time_buckets.clamp(0, 7))
        mask = torch.triu(torch.ones(seq_len, seq_len, device=tokens.device, dtype=torch.bool), diagonal=1)
        padding_mask = tokens.eq(self.pad_id)
        out = self.encoder(x, mask=mask, src_key_padding_mask=padding_mask)
        return self.norm(out)

    def logits_for_layer(self, hidden: torch.Tensor, layer_idx: int) -> torch.Tensor:
        return self.heads[layer_idx](hidden)
