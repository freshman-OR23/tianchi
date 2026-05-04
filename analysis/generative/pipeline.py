from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from ..config import AnalysisConfig
from ..data import SplitData, load_article_embeddings
from ..metrics import evaluate_topk, metrics_row
from ..utils import ensure_dir, log, save_csv, save_json
from .grid_ranker import run_grid_recall_transformer_ranker
from .model import GenerativeTransformer, TigerEncoderDecoder
from .ranker import run_recall_aware_ranker
from .semantic_id import fit_semantic_ids


PAD, BOS, MASK = 0, 1, 2


def _bucket_time_gap(delta_ms: int) -> int:
    hour = 60 * 60 * 1000
    day = 24 * hour
    if delta_ms <= hour:
        return 1
    if delta_ms <= 6 * hour:
        return 2
    if delta_ms <= day:
        return 3
    if delta_ms <= 3 * day:
        return 4
    return 5


def _layer_offsets(layer_sizes: list[int]) -> list[int]:
    offsets = [2]
    for size in layer_sizes[:-1]:
        offsets.append(offsets[-1] + size)
    return offsets


def _encode_code(code: tuple[int, ...], offsets: list[int]) -> list[int]:
    return [offset + int(value) for offset, value in zip(offsets, code)]


def _decode_code(tokens: list[int], offsets: list[int]) -> tuple[int, ...]:
    return tuple(int(token - offset) for token, offset in zip(tokens, offsets))


def _created_bucket(created_at_ts: int, quantiles: np.ndarray) -> int:
    # 文章发布时间 bucket 作为下一篇文章各层 SID token 的时间侧信息。
    return int(np.searchsorted(quantiles, created_at_ts, side="right") + 1)


class SemanticPrefixTrie:
    """合法 SID 前缀树，用于 GRID/TIGER 风格 constrained beam search。"""

    def __init__(self, codes: list[tuple[int, ...]]) -> None:
        self.children: dict[tuple[int, ...], set[int]] = {}
        for code in codes:
            for depth in range(len(code)):
                prefix = tuple(code[:depth])
                self.children.setdefault(prefix, set()).add(int(code[depth]))

    def allowed(self, prefix: tuple[int, ...]) -> set[int]:
        return self.children.get(prefix, set())


@dataclass
class UserSequence:
    items: list[int]
    times: list[int]


class GenerativeDataset(Dataset):
    def __init__(
        self,
        train_click: pd.DataFrame,
        article_to_code: dict[int, tuple[int, ...]],
        article_created: dict[int, int],
        created_quantiles: np.ndarray,
        layer_offsets: list[int],
        config: AnalysisConfig,
    ) -> None:
        self.article_to_code = article_to_code
        self.article_created = article_created
        self.created_quantiles = created_quantiles
        self.layer_offsets = layer_offsets
        self.max_items = config.generative.max_seq_items
        self.codebooks = len(layer_offsets)
        self.samples: list[tuple[int, UserSequence, int]] = []

        sorted_click = train_click.sort_values(["user_id", "click_timestamp"])
        for _, group in sorted_click.groupby("user_id", sort=False):
            items = group["click_article_id"].astype(int).tolist()
            times = group["click_timestamp"].astype(int).tolist()
            coded_positions = [idx for idx, item in enumerate(items) if item in article_to_code]
            if len(coded_positions) < 2:
                continue
            seq = UserSequence(items=items, times=times)
            user_id = int(group["user_id"].iloc[0])
            for pos in coded_positions[1:]:
                self.samples.append((user_id, seq, pos))

        self.max_len = 1 + (self.max_items + 1) * self.codebooks
        self.max_encoder_len = self.max_items * self.codebooks
        self.max_decoder_len = self.codebooks

    def __len__(self) -> int:
        return len(self.samples)

    def _build_tokens(self, seq: UserSequence, pos: int, augment: bool = False) -> tuple[list[int], list[int], list[int]]:
        target_item = seq.items[pos]
        # GRID 的 collate_with_sid_causal_duplicate 思想：训练时允许从用户历史里抽连续子序列。
        if augment and pos > 2:
            min_start = max(0, pos - self.max_items)
            start = int(np.random.randint(min_start, pos))
        else:
            start = max(0, pos - self.max_items)
        hist_items = seq.items[start:pos]
        hist_times = seq.times[start:pos]
        tokens = [BOS]
        time_buckets = [0]

        for h_idx, item in enumerate(hist_items):
            if augment and np.random.rand() < 0.08:
                continue
            code = self.article_to_code.get(item)
            if code is None:
                continue
            gap = 0 if h_idx == 0 else _bucket_time_gap(hist_times[h_idx] - hist_times[h_idx - 1])
            encoded = _encode_code(code, self.layer_offsets)
            if augment:
                encoded = [MASK if np.random.rand() < 0.04 else token for token in encoded]
            tokens.extend(encoded)
            time_buckets.extend([gap] * self.codebooks)

        target_code = self.article_to_code[target_item]
        target_created = self.article_created.get(target_item, 0)
        target_tb = _created_bucket(target_created, self.created_quantiles)
        target_tokens = _encode_code(target_code, self.layer_offsets)
        tokens.extend(target_tokens)
        time_buckets.extend([target_tb] * self.codebooks)
        return tokens[: self.max_len], time_buckets[: self.max_len], target_tokens

    def __getitem__(self, idx: int):
        _, seq, pos = self.samples[idx]
        tokens, time_buckets, _ = self._build_tokens(seq, pos, augment=True)
        pad_len = self.max_len - len(tokens)
        tokens = tokens + [PAD] * pad_len
        time_buckets = time_buckets + [0] * pad_len
        return torch.tensor(tokens, dtype=torch.long), torch.tensor(time_buckets, dtype=torch.long)


class TigerGenerativeDataset(GenerativeDataset):
    def __getitem__(self, idx: int):
        user_id, seq, pos = self.samples[idx]
        tokens, time_buckets, target_tokens = self._build_tokens(seq, pos, augment=True)
        encoder_tokens = tokens[1 : -self.codebooks] if len(tokens) > self.codebooks + 1 else []
        encoder_times = time_buckets[1 : 1 + len(encoder_tokens)]
        encoder_tokens = encoder_tokens[-self.max_encoder_len :]
        encoder_times = encoder_times[-self.max_encoder_len :]
        enc_pad = self.max_encoder_len - len(encoder_tokens)
        decoder_input = [BOS] + target_tokens[:-1]
        return (
            torch.tensor(encoder_tokens + [PAD] * enc_pad, dtype=torch.long),
            torch.tensor(encoder_times + [0] * enc_pad, dtype=torch.long),
            torch.tensor(decoder_input, dtype=torch.long),
            torch.tensor(target_tokens, dtype=torch.long),
            torch.tensor(user_id, dtype=torch.long),
        )


def _collate(batch):
    tokens = torch.stack([x[0] for x in batch])
    times = torch.stack([x[1] for x in batch])
    return tokens[:, :-1], times[:, :-1], tokens[:, 1:]


def _tiger_collate(batch):
    enc = torch.stack([x[0] for x in batch])
    times = torch.stack([x[1] for x in batch])
    dec = torch.stack([x[2] for x in batch])
    target = torch.stack([x[3] for x in batch])
    users = torch.stack([x[4] for x in batch])
    return enc, times, dec, target, users


def _loss_by_layer(
    model: GenerativeTransformer,
    hidden: torch.Tensor,
    target: torch.Tensor,
    offsets: list[int],
    layer_sizes: list[int],
    loss_fn: torch.nn.Module,
) -> torch.Tensor:
    losses = []
    for layer_idx, (offset, size) in enumerate(zip(offsets, layer_sizes)):
        mask = (target >= offset) & (target < offset + size)
        if not bool(mask.any()):
            continue
        labels = target[mask] - offset
        logits = model.logits_for_layer(hidden[mask], layer_idx)
        losses.append(loss_fn(logits, labels))
    if not losses:
        return hidden.sum() * 0.0
    return torch.stack(losses).mean()


def _tiger_loss_by_layer(
    model: TigerEncoderDecoder,
    hidden: torch.Tensor,
    target_tokens: torch.Tensor,
    offsets: list[int],
    layer_sizes: list[int],
    loss_fn: torch.nn.Module,
) -> torch.Tensor:
    losses = []
    for layer_idx, (offset, size) in enumerate(zip(offsets, layer_sizes)):
        labels = target_tokens[:, layer_idx] - offset
        logits = model.logits_for_layer(hidden[:, layer_idx], layer_idx)
        losses.append(loss_fn(logits, labels))
    return torch.stack(losses).mean()


def _history_prefix(
    query,
    article_to_code: dict[int, tuple[int, ...]],
    layer_offsets: list[int],
    max_items: int,
) -> tuple[list[int], list[int]]:
    items = [int(x) for x in query.history_items][-max_items:]
    times = [int(x) for x in query.history_timestamps][-max_items:]
    tokens = [BOS]
    tb = [0]
    for idx, item in enumerate(items):
        code = article_to_code.get(item)
        if code is None:
            continue
        gap = 0 if idx == 0 else _bucket_time_gap(times[idx] - times[idx - 1])
        encoded = _encode_code(code, layer_offsets)
        tokens.extend(encoded)
        tb.extend([gap] * len(layer_offsets))
    return tokens, tb


def _beam_generate(
    model: GenerativeTransformer,
    prefix: list[int],
    tb: list[int],
    trie: SemanticPrefixTrie,
    layer_offsets: list[int],
    layer_sizes: list[int],
    beam_size: int,
    device,
) -> tuple[list[tuple[tuple[int, ...], float]], int]:
    beams: list[tuple[list[int], list[int], tuple[int, ...], float]] = [(prefix[:], tb[:], tuple(), 0.0)]
    invalid_expansions = 0
    for layer_idx, (offset, size) in enumerate(zip(layer_offsets, layer_sizes)):
        new_beams = []
        for toks, times, code_prefix, score in beams:
            allowed = trie.allowed(code_prefix)
            if not allowed:
                invalid_expansions += size
                continue
            x = torch.tensor(toks, dtype=torch.long, device=device).unsqueeze(0)
            t = torch.tensor(times, dtype=torch.long, device=device).unsqueeze(0)
            with torch.no_grad():
                hidden = model(x, t)[0, -1]
                logp = torch.log_softmax(model.logits_for_layer(hidden, layer_idx), dim=-1)
            allowed_ids = sorted(allowed)
            vals = logp[torch.tensor(allowed_ids, dtype=torch.long, device=device)]
            top_vals, top_idx = torch.topk(vals, k=min(beam_size, len(allowed_ids)))
            for val, idx in zip(top_vals.tolist(), top_idx.tolist()):
                code_value = int(allowed_ids[int(idx)])
                token = int(offset + code_value)
                new_beams.append((toks + [token], times + [1], code_prefix + (code_value,), score + float(val)))
            invalid_expansions += max(0, size - len(allowed_ids))
        beams = sorted(new_beams, key=lambda x: x[3], reverse=True)[:beam_size]
        if not beams:
            break
    return [(code, score) for _, _, code, score in beams], invalid_expansions


def _batch_score_recall(
    model: GenerativeTransformer,
    valid_query: pd.DataFrame,
    article_to_code: dict[int, tuple[int, ...]],
    layer_offsets: list[int],
    layer_sizes: list[int],
    popularity: dict[int, int],
    max_items: int,
    recall_num: int,
    device,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """full 模式的快速评估：批量计算下一篇 SID 各层概率，再对真实文章 SID 表打分。

    这不是逐 token beam search，而是把所有真实文章 SID 当作候选集合做向量化 scoring。
    好处是仍然只在合法文章 SID 上评估，且能在全量验证用户上快速得到生成式召回指标。
    """

    article_ids = np.asarray(sorted(article_to_code), dtype=np.int32)
    code_matrix = np.asarray([article_to_code[int(aid)] for aid in article_ids], dtype=np.int32)
    article_pos = {int(aid): idx for idx, aid in enumerate(article_ids.tolist())}
    pop_arr = np.asarray([popularity.get(int(aid), 0) for aid in article_ids], dtype=np.float32)
    pop_arr = np.log1p(pop_arr)
    rows: list[list[float | int]] = []
    empty_users = 0
    batch_size = 256
    topn = min(max(recall_num * 4, 200), len(article_ids))
    queries = list(valid_query.itertuples(index=False))

    for start in range(0, len(queries), batch_size):
        batch = queries[start : start + batch_size]
        prefixes, times, lengths = [], [], []
        for q in batch:
            prefix, tb = _history_prefix(q, article_to_code, layer_offsets, max_items)
            prefixes.append(prefix)
            times.append(tb)
            lengths.append(len(prefix))
        max_len = max(lengths)
        x = torch.full((len(batch), max_len), PAD, dtype=torch.long, device=device)
        t = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
        for row_idx, (prefix, tb) in enumerate(zip(prefixes, times)):
            x[row_idx, : len(prefix)] = torch.tensor(prefix, dtype=torch.long, device=device)
            t[row_idx, : len(tb)] = torch.tensor(tb, dtype=torch.long, device=device)

        with torch.no_grad():
            hidden = model(x, t)
            last_pos = torch.tensor(lengths, dtype=torch.long, device=device) - 1
            reps = hidden[torch.arange(len(batch), device=device), last_pos]
            layer_logps = [
                torch.log_softmax(model.logits_for_layer(reps, layer_idx), dim=-1).detach().cpu().numpy()
                for layer_idx in range(len(layer_sizes))
            ]

        scores = np.zeros((len(batch), len(article_ids)), dtype=np.float32)
        for layer_idx in range(len(layer_sizes)):
            scores += layer_logps[layer_idx][:, code_matrix[:, layer_idx]]
        scores += 1e-6 * pop_arr[None, :]

        for row_idx, q in enumerate(batch):
            hist_set = set(int(x) for x in q.history_items)
            for aid in hist_set:
                pos = article_pos.get(aid)
                if pos is not None:
                    scores[row_idx, pos] = -np.inf
            idx_part = np.argpartition(-scores[row_idx], kth=topn - 1)[:topn]
            idx_order = idx_part[np.argsort(-scores[row_idx, idx_part])]
            added = 0
            seen: set[int] = set()
            for idx in idx_order:
                aid = int(article_ids[idx])
                if aid in hist_set or aid in seen or not np.isfinite(scores[row_idx, idx]):
                    continue
                seen.add(aid)
                rows.append([int(q.user_id), aid, float(scores[row_idx, idx])])
                added += 1
                if added >= recall_num:
                    break
            if added == 0:
                empty_users += 1
        if (start // batch_size) % 20 == 0:
            log(f"generative fast scoring users={min(start + batch_size, len(queries)):,}/{len(queries):,}")

    preds = pd.DataFrame(rows, columns=["user_id", "click_article_id", "pred_score"])
    diag = {"empty_user_count": int(empty_users), "valid_generated_code_count": int(len(rows)), "invalid_prefix_expansions_pruned": 0}
    return preds, diag


def _batch_score_recall_tiger(
    model: TigerEncoderDecoder,
    valid_query: pd.DataFrame,
    article_to_code: dict[int, tuple[int, ...]],
    layer_offsets: list[int],
    layer_sizes: list[int],
    popularity: dict[int, int],
    max_items: int,
    recall_num: int,
    device,
) -> tuple[pd.DataFrame, dict[str, int]]:
    article_ids = np.asarray(sorted(article_to_code), dtype=np.int32)
    code_matrix = np.asarray([article_to_code[int(aid)] for aid in article_ids], dtype=np.int32)
    article_pos = {int(aid): idx for idx, aid in enumerate(article_ids.tolist())}
    pop_arr = np.log1p(np.asarray([popularity.get(int(aid), 0) for aid in article_ids], dtype=np.float32))
    rows: list[list[float | int]] = []
    empty_users = 0
    batch_size = 256
    topn = min(max(recall_num * 4, 200), len(article_ids))
    queries = list(valid_query.itertuples(index=False))
    max_encoder_len = max_items * len(layer_sizes)

    for start in range(0, len(queries), batch_size):
        batch = queries[start : start + batch_size]
        enc_rows, time_rows, user_ids = [], [], []
        for q in batch:
            prefix, tb = _history_prefix(q, article_to_code, layer_offsets, max_items)
            enc = prefix[1:][-max_encoder_len:]
            et = tb[1:][-max_encoder_len:]
            enc_rows.append(enc)
            time_rows.append(et)
            user_ids.append(int(q.user_id))
        x = torch.full((len(batch), max_encoder_len), PAD, dtype=torch.long, device=device)
        t = torch.zeros((len(batch), max_encoder_len), dtype=torch.long, device=device)
        for row_idx, (enc, et) in enumerate(zip(enc_rows, time_rows)):
            if enc:
                x[row_idx, : len(enc)] = torch.tensor(enc, dtype=torch.long, device=device)
                t[row_idx, : len(et)] = torch.tensor(et, dtype=torch.long, device=device)
        user_tensor = torch.tensor(user_ids, dtype=torch.long, device=device)
        dec_input = torch.full((len(batch), len(layer_sizes)), BOS, dtype=torch.long, device=device)
        with torch.no_grad():
            memory, padding = model.encode(x, t, user_tensor)
            hidden = model.decode(dec_input, memory, padding)
            layer_logps = [
                torch.log_softmax(model.logits_for_layer(hidden[:, layer_idx], layer_idx), dim=-1).detach().cpu().numpy()
                for layer_idx in range(len(layer_sizes))
            ]

        scores = np.zeros((len(batch), len(article_ids)), dtype=np.float32)
        for layer_idx in range(len(layer_sizes)):
            scores += layer_logps[layer_idx][:, code_matrix[:, layer_idx]]
        scores += 1e-6 * pop_arr[None, :]

        for row_idx, q in enumerate(batch):
            hist_set = set(int(x) for x in q.history_items)
            for aid in hist_set:
                pos = article_pos.get(aid)
                if pos is not None:
                    scores[row_idx, pos] = -np.inf
            idx_part = np.argpartition(-scores[row_idx], kth=topn - 1)[:topn]
            idx_order = idx_part[np.argsort(-scores[row_idx, idx_part])]
            added = 0
            seen: set[int] = set()
            for idx in idx_order:
                aid = int(article_ids[idx])
                if aid in hist_set or aid in seen or not np.isfinite(scores[row_idx, idx]):
                    continue
                seen.add(aid)
                rows.append([int(q.user_id), aid, float(scores[row_idx, idx])])
                added += 1
                if added >= recall_num:
                    break
            if added == 0:
                empty_users += 1
        if (start // batch_size) % 20 == 0:
            log(f"tiger generative scoring users={min(start + batch_size, len(queries)):,}/{len(queries):,}")

    preds = pd.DataFrame(rows, columns=["user_id", "click_article_id", "pred_score"])
    diag = {"empty_user_count": int(empty_users), "valid_generated_code_count": int(len(rows)), "invalid_prefix_expansions_pruned": 0}
    return preds, diag


def run_generative(config: AnalysisConfig, split: SplitData) -> tuple[pd.DataFrame, pd.DataFrame]:
    out_dir = ensure_dir(config.output_dir / "generative")
    needed = set(split.train_no_label["click_article_id"].astype(int).tolist())
    needed.update(split.valid_label["label_article_id"].astype(int).tolist())
    article_vectors, _, index_to_article_id = load_article_embeddings(config.root_dir, needed)
    article_to_code, code_to_articles, diagnostics = fit_semantic_ids(config, article_vectors, index_to_article_id)

    max_dedup = int(diagnostics.get("max_collision_size", 1) or 1)
    layer_sizes = list(config.generative.semantic_codebook_sizes) + [max_dedup]
    layer_offsets = _layer_offsets(layer_sizes)
    trie = SemanticPrefixTrie(list(code_to_articles.keys()))
    article_created = split.articles.set_index("article_id")["created_at_ts"].astype(int).to_dict()
    created_vals = split.articles["created_at_ts"].astype(int).to_numpy()
    created_quantiles = np.quantile(created_vals, [0.2, 0.4, 0.6, 0.8]).astype(np.int64)

    diagnostics.update(
        {
            "model_type": "TIGER-style encoder-decoder with user embedding, item dropping, token masking and contiguous subsequence augmentation",
            "layer_sizes": layer_sizes,
            "beam_size": int(config.generative.beam_size),
            "full_eval_strategy": "tiger_encoder_decoder_batched_legal_sid_scoring",
            "uses_competition_article_embedding": True,
        }
    )
    save_json(diagnostics, out_dir / "semantic_id_diagnostics.json")

    dataset = TigerGenerativeDataset(
        split.train_no_label,
        article_to_code,
        article_created,
        created_quantiles,
        layer_offsets,
        config,
    )
    if len(dataset) == 0:
        empty = pd.DataFrame(columns=["user_id", "click_article_id", "pred_score"])
        metrics = pd.DataFrame([metrics_row("generative", "final", "semantic_transformer", evaluate_topk(empty, split.valid_label))])
        return metrics, empty

    device = torch.device("cuda" if config.use_gpu and torch.cuda.is_available() else "cpu")
    model = TigerEncoderDecoder(
        layer_sizes,
        config.generative.d_model,
        config.generative.n_heads,
        config.generative.n_layers,
        dataset.max_encoder_len,
        dataset.max_decoder_len,
        PAD,
    ).to(device)
    loader = DataLoader(dataset, batch_size=config.generative.batch_size, shuffle=True, collate_fn=_tiger_collate)
    opt = torch.optim.AdamW(model.parameters(), lr=config.generative.learning_rate)
    loss_fn = torch.nn.CrossEntropyLoss()
    model.train()
    for epoch in range(config.mode_config.generative_epochs):
        total_loss = 0.0
        for x, tb, dec, y, users in loader:
            x, tb, dec, y, users = x.to(device), tb.to(device), dec.to(device), y.to(device), users.to(device)
            opt.zero_grad(set_to_none=True)
            hidden = model(x, tb, users, dec)
            loss = _tiger_loss_by_layer(model, hidden, y, layer_offsets, layer_sizes, loss_fn)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += float(loss.item())
        log(f"tiger generative epoch={epoch + 1} loss={total_loss / max(1, len(loader)):.6f}")

    popularity = split.train_no_label["click_article_id"].value_counts().to_dict()
    model.eval()
    log("tiger generative: fast batched legal-SID scoring")
    preds, infer_diag = _batch_score_recall_tiger(
        model,
        split.valid_query,
        article_to_code,
        layer_offsets,
        layer_sizes,
        popularity,
        config.generative.max_seq_items,
        config.generative.beam_size,
        device,
    )
    metric = evaluate_topk(preds, split.valid_label)
    metric.update(infer_diag)
    metrics = pd.DataFrame([metrics_row("generative", "final", "semantic_transformer", metric)])
    save_csv(preds, out_dir / "generative_predictions.csv")
    save_csv(metrics, out_dir / "generative_metrics.csv")
    merged_path = config.output_dir / "best" / "merged_candidates.csv"
    if merged_path.exists():
        rank_metrics, rank_preds = run_recall_aware_ranker(config, split)
        grid_metrics, grid_preds = run_grid_recall_transformer_ranker(config, split)
        metrics = pd.concat([metrics, rank_metrics, grid_metrics], ignore_index=True)
        save_csv(metrics, out_dir / "generative_all_metrics.csv")
        return metrics, grid_preds
    log("recall-aware ranker skipped: best merged_candidates.csv not found")
    return metrics, preds
