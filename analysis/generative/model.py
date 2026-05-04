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
        self.vocab_size = 3 + sum(layer_sizes)
        self.token_offsets = [3]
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


class TigerEncoderDecoder(nn.Module):
    """更贴近 GRID/TIGER 的 encoder-decoder 生成式推荐模型。

    Encoder 读取用户历史 SID token 序列，并注入 user embedding；Decoder 从 BOS 开始逐层预测
    下一篇文章的 SID。每个 SID hierarchy 使用独立分类头，以支持不同码本宽度。
    """

    def __init__(
        self,
        layer_sizes: list[int],
        d_model: int,
        n_heads: int,
        n_layers: int,
        max_encoder_len: int,
        max_decoder_len: int,
        pad_id: int,
        num_user_bins: int = 200_003,
    ) -> None:
        super().__init__()
        self.layer_sizes = layer_sizes
        self.pad_id = pad_id
        self.codebooks = len(layer_sizes)
        self.vocab_size = 3 + sum(layer_sizes)
        self.token_offsets = [3]
        for size in layer_sizes[:-1]:
            self.token_offsets.append(self.token_offsets[-1] + size)

        self.token_emb = nn.Embedding(self.vocab_size, d_model, padding_idx=pad_id)
        self.encoder_pos_emb = nn.Embedding(max_encoder_len + 1, d_model)
        self.decoder_pos_emb = nn.Embedding(max_decoder_len, d_model)
        self.time_emb = nn.Embedding(8, d_model)
        self.user_emb = nn.Embedding(num_user_bins, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=0.15,
            batch_first=True,
        )
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=0.15,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.heads = nn.ModuleList([nn.Linear(d_model, size) for size in layer_sizes])

    def encode(self, tokens: torch.Tensor, time_buckets: torch.Tensor, user_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len = tokens.shape
        user_tok = self.user_emb(torch.remainder(user_ids.long(), self.user_emb.num_embeddings)).unsqueeze(1)
        pos = torch.arange(seq_len + 1, device=tokens.device).unsqueeze(0).expand(bsz, -1)
        tok_emb = self.token_emb(tokens)
        time_emb = self.time_emb(time_buckets.clamp(0, 7))
        hist_emb = tok_emb + time_emb
        x = torch.cat([user_tok, hist_emb], dim=1) + self.encoder_pos_emb(pos)
        padding_mask = torch.cat([torch.zeros(bsz, 1, dtype=torch.bool, device=tokens.device), tokens.eq(self.pad_id)], dim=1)
        memory = self.encoder(x, src_key_padding_mask=padding_mask)
        return memory, padding_mask

    def decode(self, decoder_tokens: torch.Tensor, memory: torch.Tensor, memory_padding_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = decoder_tokens.shape
        pos = torch.arange(seq_len, device=decoder_tokens.device).unsqueeze(0).expand(bsz, -1)
        x = self.token_emb(decoder_tokens) + self.decoder_pos_emb(pos)
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=decoder_tokens.device, dtype=torch.bool), diagonal=1)
        out = self.decoder(
            tgt=x,
            memory=memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=decoder_tokens.eq(self.pad_id),
            memory_key_padding_mask=memory_padding_mask,
        )
        return self.norm(out)

    def forward(self, encoder_tokens: torch.Tensor, time_buckets: torch.Tensor, user_ids: torch.Tensor, decoder_tokens: torch.Tensor) -> torch.Tensor:
        memory, memory_padding_mask = self.encode(encoder_tokens, time_buckets, user_ids)
        return self.decode(decoder_tokens, memory, memory_padding_mask)

    def logits_for_layer(self, hidden: torch.Tensor, layer_idx: int) -> torch.Tensor:
        return self.heads[layer_idx](hidden)


class GridCandidateTransformerRanker(nn.Module):
    """GRID 风格候选重排器：用用户历史 SID 序列编码兴趣，再对召回候选逐个打分。

    这个模型保留 Transformer 作为排序主干，召回信息主要通过两条路径进入：
    - 候选集合来自多路召回池；
    - 候选文章的 SID 由“内容 embedding + 召回画像”共同量化得到。
    """

    def __init__(
        self,
        layer_sizes: list[int],
        recall_dim: int,
        meta_dim: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        max_history_items: int,
        pad_id: int,
        num_user_bins: int = 200_003,
    ) -> None:
        super().__init__()
        self.layer_sizes = layer_sizes
        self.pad_id = pad_id
        self.codebooks = len(layer_sizes)
        self.vocab_size = 3 + sum(layer_sizes)
        self.token_offsets = [3]
        for size in layer_sizes[:-1]:
            self.token_offsets.append(self.token_offsets[-1] + size)

        max_seq_len = max_history_items * self.codebooks + 1
        self.token_emb = nn.Embedding(self.vocab_size, d_model, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.time_emb = nn.Embedding(8, d_model)
        self.user_emb = nn.Embedding(num_user_bins, d_model)
        self.sid_embs = nn.ModuleList([nn.Embedding(max(1, int(size)), d_model) for size in layer_sizes])
        self.recall_proj = nn.Sequential(nn.Linear(recall_dim, d_model), nn.ReLU(), nn.LayerNorm(d_model))
        self.meta_proj = nn.Sequential(nn.Linear(meta_dim, d_model), nn.ReLU(), nn.LayerNorm(d_model))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=0.15,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.scorer = nn.Sequential(
            nn.Linear(d_model * 6, d_model * 2),
            nn.ReLU(),
            nn.Dropout(0.12),
            nn.Linear(d_model * 2, 1),
        )

    def encode_history(self, tokens: torch.Tensor, time_buckets: torch.Tensor, user_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len = tokens.shape
        user_tok = self.user_emb(torch.remainder(user_ids.long(), self.user_emb.num_embeddings)).unsqueeze(1)
        pos = torch.arange(seq_len + 1, device=tokens.device).unsqueeze(0).expand(bsz, -1)
        hist = self.token_emb(tokens) + self.time_emb(time_buckets.clamp(0, 7))
        x = torch.cat([user_tok, hist], dim=1) + self.pos_emb(pos)
        padding = torch.cat([torch.zeros(bsz, 1, dtype=torch.bool, device=tokens.device), tokens.eq(self.pad_id)], dim=1)
        memory = self.encoder(x, src_key_padding_mask=padding)
        valid = (~padding).float().unsqueeze(-1)
        pooled = (memory * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        return self.norm(memory[:, 0] + pooled), padding

    def candidate_repr(self, sid_codes: torch.Tensor, recall_feat: torch.Tensor, meta_feat: torch.Tensor) -> torch.Tensor:
        sid_parts = [emb(sid_codes[:, idx].clamp(0, emb.num_embeddings - 1)) for idx, emb in enumerate(self.sid_embs)]
        sid = torch.stack(sid_parts, dim=1).mean(dim=1)
        return self.norm(sid + self.recall_proj(recall_feat) + self.meta_proj(meta_feat))

    def forward(
        self,
        hist_tokens: torch.Tensor,
        time_buckets: torch.Tensor,
        user_ids: torch.Tensor,
        sid_codes: torch.Tensor,
        recall_feat: torch.Tensor,
        meta_feat: torch.Tensor,
    ) -> torch.Tensor:
        user = self.encode_history(hist_tokens, time_buckets, user_ids)[0]
        cand = self.candidate_repr(sid_codes, recall_feat, meta_feat)
        recall = self.recall_proj(recall_feat)
        meta = self.meta_proj(meta_feat)
        pair = torch.cat([user, cand, user * cand, torch.abs(user - cand), recall, meta], dim=1)
        return self.scorer(pair).squeeze(1)
