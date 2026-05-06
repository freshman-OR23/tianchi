from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ..config import AnalysisConfig
from ..data import SplitData, load_article_embeddings
from ..metrics import evaluate_topk, metrics_row
from ..utils import ensure_dir, load_pickle, log, save_csv, save_json, save_pickle
from .model import GridCandidateTransformerRanker
from .ranker import META_FEATURE_COLS, RECALL_FEATURE_COLS, _build_context_maps, _meta_frame, _sample_rank_training_df
from .recall_semantic_id import fit_recall_aware_semantic_ids


PAD = 0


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


class GridCandidateDataset(Dataset):
    def __init__(
        self,
        hist_tokens: np.ndarray,
        hist_times: np.ndarray,
        user_ids: np.ndarray,
        recall_feats: np.ndarray,
        meta_feats: np.ndarray,
        sid_codes: np.ndarray,
        labels: np.ndarray,
    ) -> None:
        self.hist_tokens = hist_tokens
        self.hist_times = hist_times
        self.user_ids = user_ids
        self.recall_feats = recall_feats
        self.meta_feats = meta_feats
        self.sid_codes = sid_codes
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return (
            torch.tensor(self.hist_tokens[idx], dtype=torch.long),
            torch.tensor(self.hist_times[idx], dtype=torch.long),
            torch.tensor(self.user_ids[idx], dtype=torch.long),
            torch.tensor(self.sid_codes[idx], dtype=torch.long),
            torch.tensor(self.recall_feats[idx], dtype=torch.float32),
            torch.tensor(self.meta_feats[idx], dtype=torch.float32),
            torch.tensor(self.labels[idx], dtype=torch.float32),
        )


def _build_history_token_maps(
    split: SplitData,
    article_to_code: dict[int, tuple[int, ...]],
    layer_offsets: list[int],
    max_items: int,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    max_len = max_items * len(layer_offsets)
    token_map: dict[int, np.ndarray] = {}
    time_map: dict[int, np.ndarray] = {}
    for row in split.valid_query.itertuples(index=False):
        items = [int(x) for x in row.history_items][-max_items:]
        times = [int(x) for x in row.history_timestamps][-max_items:]
        tokens: list[int] = []
        time_buckets: list[int] = []
        for idx, item in enumerate(items):
            code = article_to_code.get(item)
            if code is None:
                continue
            gap = 0 if idx == 0 else _bucket_time_gap(times[idx] - times[idx - 1])
            encoded = _encode_code(code, layer_offsets)
            tokens.extend(encoded)
            time_buckets.extend([gap] * len(layer_offsets))
        token_arr = np.full(max_len, PAD, dtype=np.int64)
        time_arr = np.zeros(max_len, dtype=np.int64)
        keep_tokens = tokens[-max_len:]
        keep_times = time_buckets[-max_len:]
        if keep_tokens:
            token_arr[: len(keep_tokens)] = np.asarray(keep_tokens, dtype=np.int64)
            time_arr[: len(keep_times)] = np.asarray(keep_times, dtype=np.int64)
        token_map[int(row.user_id)] = token_arr
        time_map[int(row.user_id)] = time_arr
    return token_map, time_map


def _prepare_grid_arrays(
    df: pd.DataFrame,
    token_map: dict[int, np.ndarray],
    time_map: dict[int, np.ndarray],
    recall_mean: pd.Series,
    recall_std: pd.Series,
    meta_mean: pd.Series,
    meta_std: pd.Series,
    article_to_code: dict[int, tuple[int, ...]],
    article_ctx: dict[int, dict[str, float]],
    user_ctx: dict[int, dict[str, float]],
    user_last_code: dict[int, tuple[int, ...] | None],
    code_len: int,
    max_hist_tokens: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    hist_tokens = np.zeros((len(df), max_hist_tokens), dtype=np.int64)
    hist_times = np.zeros((len(df), max_hist_tokens), dtype=np.int64)
    user_ids = df["user_id"].astype(np.int64).to_numpy()
    for start in range(0, len(df), 250000):
        sub_users = user_ids[start : start + 250000]
        hist_tokens[start : start + len(sub_users)] = np.vstack([token_map.get(int(uid), np.full(max_hist_tokens, PAD, dtype=np.int64)) for uid in sub_users])
        hist_times[start : start + len(sub_users)] = np.vstack([time_map.get(int(uid), np.zeros(max_hist_tokens, dtype=np.int64)) for uid in sub_users])

    recall = df[RECALL_FEATURE_COLS].replace([np.inf, -np.inf], 0).fillna(0).astype(np.float32)
    recall_feats = ((recall - recall_mean) / recall_std.replace(0, 1.0)).fillna(0).to_numpy(np.float32)
    meta, sid_codes = _meta_frame(df, article_to_code, article_ctx, user_ctx, user_last_code, code_len)
    meta_feats = ((meta - meta_mean) / meta_std.replace(0, 1.0)).fillna(0).to_numpy(np.float32)
    return hist_tokens, hist_times, user_ids, recall_feats, meta_feats, sid_codes


def _predict_grid_in_chunks(
    model: GridCandidateTransformerRanker,
    candidates: pd.DataFrame,
    token_map: dict[int, np.ndarray],
    time_map: dict[int, np.ndarray],
    recall_mean: pd.Series,
    recall_std: pd.Series,
    meta_mean: pd.Series,
    meta_std: pd.Series,
    article_to_code: dict[int, tuple[int, ...]],
    article_ctx: dict[int, dict[str, float]],
    user_ctx: dict[int, dict[str, float]],
    user_last_code: dict[int, tuple[int, ...] | None],
    code_len: int,
    max_hist_tokens: int,
    device: torch.device,
    chunk_size: int = 120000,
    predict_batch_size: int = 1024,
) -> pd.DataFrame:
    rows = []
    model.eval()
    for start in range(0, len(candidates), chunk_size):
        sub = candidates.iloc[start : start + chunk_size].copy()
        arrays = _prepare_grid_arrays(
            sub,
            token_map,
            time_map,
            recall_mean,
            recall_std,
            meta_mean,
            meta_std,
            article_to_code,
            article_ctx,
            user_ctx,
            user_last_code,
            code_len,
            max_hist_tokens,
        )
        hist_tokens, hist_times, user_ids, recall_feats, meta_feats, sid_codes = arrays
        preds = []
        with torch.no_grad():
            for batch_start in range(0, len(sub), predict_batch_size):
                sl = slice(batch_start, batch_start + predict_batch_size)
                pred = torch.sigmoid(
                    model(
                        torch.tensor(hist_tokens[sl], dtype=torch.long, device=device),
                        torch.tensor(hist_times[sl], dtype=torch.long, device=device),
                        torch.tensor(user_ids[sl], dtype=torch.long, device=device),
                        torch.tensor(sid_codes[sl], dtype=torch.long, device=device),
                        torch.tensor(recall_feats[sl], dtype=torch.float32, device=device),
                        torch.tensor(meta_feats[sl], dtype=torch.float32, device=device),
                    )
                )
                preds.append(pred.detach().cpu().numpy())
        scored = sub[["user_id", "click_article_id"]].copy()
        scored["pred_score"] = np.concatenate(preds).astype(np.float32)
        rows.append(scored)
        log(f"grid transformer ranker predicted rows={min(start + chunk_size, len(candidates)):,}/{len(candidates):,}")
    return pd.concat(rows, ignore_index=True)


def run_grid_recall_transformer_ranker(config: AnalysisConfig, split: SplitData) -> tuple[pd.DataFrame, pd.DataFrame]:
    out_dir = ensure_dir(config.output_dir / "generative")
    recall_weight = 1.5
    merged_path = config.output_dir / "best" / "merged_candidates.csv"
    if not merged_path.exists():
        raise FileNotFoundError(f"Need best merged candidates first: {merged_path}")

    log("grid transformer ranker: loading merged candidates")
    candidates = pd.read_csv(merged_path)
    eval_users = set(split.valid_label["user_id"].astype(int).tolist())
    candidates = candidates[candidates["user_id"].isin(eval_users)].copy()
    users = split.valid_label["user_id"].drop_duplicates().sample(frac=1.0, random_state=config.random_state).tolist()
    split_idx = int(len(users) * (1.0 - config.mode_config.rank_valid_ratio))
    train_users = set(int(x) for x in users[:split_idx])
    valid_users = set(int(x) for x in users[split_idx:])

    needed = set(candidates["click_article_id"].astype(int).unique().tolist())
    for row in split.valid_query.itertuples(index=False):
        needed.update(int(x) for x in row.history_items[-config.generative.max_seq_items :])
    log(f"grid transformer ranker: loading embeddings for {len(needed):,} articles")
    article_vectors, _, index_to_article_id = load_article_embeddings(config.root_dir, needed)
    sid_cache_path = out_dir / "grid_sid_cache.pkl"
    cache_key = {
        "mode": config.mode,
        "semantic_codebook_sizes": list(config.generative.semantic_codebook_sizes),
        "max_seq_items": int(config.generative.max_seq_items),
        "article_count": int(len(index_to_article_id) - 1),
        "candidate_rows": int(len(candidates)),
        "recall_weight": float(recall_weight),
        "sid_builder": "rqvae_with_kmeans_initialization",
    }
    if sid_cache_path.exists():
        cache = load_pickle(sid_cache_path)
        if cache.get("cache_key") == cache_key:
            log(f"grid transformer ranker: loading SID cache {sid_cache_path}")
            article_to_code = cache["article_to_code"]
            diagnostics = cache["diagnostics"]
        else:
            article_to_code, _, diagnostics = fit_recall_aware_semantic_ids(config, article_vectors, index_to_article_id, candidates, recall_weight=recall_weight)
            save_pickle({"cache_key": cache_key, "article_to_code": article_to_code, "diagnostics": diagnostics}, sid_cache_path)
    else:
        article_to_code, _, diagnostics = fit_recall_aware_semantic_ids(config, article_vectors, index_to_article_id, candidates, recall_weight=recall_weight)
        save_pickle({"cache_key": cache_key, "article_to_code": article_to_code, "diagnostics": diagnostics}, sid_cache_path)
    max_dedup = int(diagnostics.get("max_collision_size", 1) or 1)
    sid_sizes = list(config.generative.semantic_codebook_sizes) + [max_dedup]
    code_len = len(sid_sizes)
    layer_offsets = _layer_offsets(sid_sizes)
    max_hist_tokens = config.generative.max_seq_items * code_len

    article_ctx, user_ctx, user_last_code = _build_context_maps(split, article_to_code)
    token_map, time_map = _build_history_token_maps(split, article_to_code, layer_offsets, config.generative.max_seq_items)
    diagnostics.update(
        {
            "model_type": "GRID-style recall-aware SID + Transformer candidate ranker",
            "uses_best_recall_candidates": True,
            "ranker_backbone": "TransformerEncoder over user history SID tokens",
        }
    )
    save_json(diagnostics, out_dir / "grid_recall_transformer_diagnostics.json")

    log("grid transformer ranker: sampling train negatives")
    train_df = _sample_rank_training_df(candidates, split.valid_label, train_users, config.random_state)
    recall_base = train_df[RECALL_FEATURE_COLS].replace([np.inf, -np.inf], 0).fillna(0).astype(np.float32)
    recall_mean = recall_base.mean()
    recall_std = recall_base.std(ddof=0).replace(0, 1.0)
    meta_base, _ = _meta_frame(train_df, article_to_code, article_ctx, user_ctx, user_last_code, code_len)
    meta_mean = meta_base.mean()
    meta_std = meta_base.std(ddof=0).replace(0, 1.0)
    arrays = _prepare_grid_arrays(
        train_df,
        token_map,
        time_map,
        recall_mean,
        recall_std,
        meta_mean,
        meta_std,
        article_to_code,
        article_ctx,
        user_ctx,
        user_last_code,
        code_len,
        max_hist_tokens,
    )
    hist_tokens, hist_times, user_ids, recall_feats, meta_feats, sid_codes = arrays
    labels = train_df["label"].astype(np.float32).to_numpy()

    device = torch.device("cuda" if config.use_gpu and torch.cuda.is_available() else "cpu")
    model = GridCandidateTransformerRanker(
        sid_sizes,
        len(RECALL_FEATURE_COLS),
        len(META_FEATURE_COLS),
        config.generative.d_model,
        config.generative.n_heads,
        config.generative.n_layers,
        config.generative.max_seq_items,
        PAD,
    ).to(device)
    dataset = GridCandidateDataset(hist_tokens, hist_times, user_ids, recall_feats, meta_feats, sid_codes, labels)
    loader = DataLoader(dataset, batch_size=config.generative.batch_size, shuffle=True)
    pos = max(1.0, float(labels.sum()))
    neg = max(1.0, float(len(labels) - labels.sum()))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg / pos, dtype=torch.float32, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-5)
    model.train()
    for epoch in range(config.mode_config.generative_epochs):
        total = 0.0
        for h, tb, uid, sid, r, m, y in loader:
            h, tb, uid, sid, r, m, y = h.to(device), tb.to(device), uid.to(device), sid.to(device), r.to(device), m.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(h, tb, uid, sid, r, m), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.item())
        log(f"grid transformer ranker epoch={epoch + 1} loss={total / max(1, len(loader)):.6f}")

    valid_candidates = candidates[candidates["user_id"].isin(valid_users)].copy()
    valid_scored = _predict_grid_in_chunks(
        model,
        valid_candidates,
        token_map,
        time_map,
        recall_mean,
        recall_std,
        meta_mean,
        meta_std,
        article_to_code,
        article_ctx,
        user_ctx,
        user_last_code,
        code_len,
        max_hist_tokens,
        device,
    )
    valid_labels = split.valid_label[split.valid_label["user_id"].isin(valid_users)]
    valid_metric = evaluate_topk(valid_scored, valid_labels)
    all_scored = _predict_grid_in_chunks(
        model,
        candidates,
        token_map,
        time_map,
        recall_mean,
        recall_std,
        meta_mean,
        meta_std,
        article_to_code,
        article_ctx,
        user_ctx,
        user_last_code,
        code_len,
        max_hist_tokens,
        device,
    )
    final_metric = evaluate_topk(all_scored, split.valid_label)
    metric_df = pd.DataFrame(
        [
            metrics_row("generative", "grid_rank_valid", "grid_recall_sid_transformer_ranker", valid_metric),
            metrics_row("generative", "grid_final_refit_style", "grid_recall_sid_transformer_ranker", final_metric),
        ]
    )
    save_csv(valid_scored, out_dir / "grid_recall_transformer_valid_predictions.csv")
    save_csv(all_scored, out_dir / "grid_recall_transformer_predictions.csv")
    save_csv(metric_df, out_dir / "grid_recall_transformer_metrics.csv")
    return metric_df, all_scored
