from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ..config import AnalysisConfig
from ..data import SplitData, load_article_embeddings
from ..metrics import evaluate_topk, metrics_row
from ..utils import ensure_dir, log, save_csv, save_json
from .semantic_id import fit_semantic_ids


RECALL_FEATURE_COLS = [
    "itemcf_seed_score_norm",
    "itemcf_seed_rank",
    "itemcf_seed_rr",
    "itemcf_seed_flag",
    "deep_content_score_norm",
    "deep_content_rank",
    "deep_content_rr",
    "deep_content_flag",
    "global_dayhot_score_norm",
    "global_dayhot_rank",
    "global_dayhot_rr",
    "global_dayhot_flag",
    "city_dayhot_score_norm",
    "city_dayhot_rank",
    "city_dayhot_rr",
    "city_dayhot_flag",
    "recent3_cold_score_norm",
    "recent3_cold_rank",
    "recent3_cold_rr",
    "recent3_cold_flag",
    "source_cnt",
    "score_norm_sum",
    "rr_sum",
    "rank_min",
    "rank_mean",
    "pred_score",
]

META_FEATURE_COLS = [
    "article_click_cnt_log",
    "article_user_cnt_log",
    "article_created_gap_abs_days",
    "article_words_diff",
    "is_last_category_match",
    "is_pref_category_match",
    "sid_prefix_last_match",
]


class RecallAwareDataset(Dataset):
    def __init__(
        self,
        user_vecs: np.ndarray,
        cand_vecs: np.ndarray,
        recall_feats: np.ndarray,
        meta_feats: np.ndarray,
        sid_codes: np.ndarray,
        labels: np.ndarray,
    ) -> None:
        self.user_vecs = user_vecs
        self.cand_vecs = cand_vecs
        self.recall_feats = recall_feats
        self.meta_feats = meta_feats
        self.sid_codes = sid_codes
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return (
            torch.tensor(self.user_vecs[idx], dtype=torch.float32),
            torch.tensor(self.cand_vecs[idx], dtype=torch.float32),
            torch.tensor(self.recall_feats[idx], dtype=torch.float32),
            torch.tensor(self.meta_feats[idx], dtype=torch.float32),
            torch.tensor(self.sid_codes[idx], dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.float32),
        )


class RecallAwareRanker(nn.Module):
    """召回感知神经排序器：FFN 融合内容 embedding、SID embedding、召回动态特征和文章上下文。"""

    def __init__(self, emb_dim: int, recall_dim: int, meta_dim: int, sid_sizes: list[int], hidden_dim: int = 320) -> None:
        super().__init__()
        self.user_proj = nn.Sequential(nn.Linear(emb_dim, hidden_dim), nn.ReLU(), nn.LayerNorm(hidden_dim))
        self.item_proj = nn.Sequential(nn.Linear(emb_dim, hidden_dim), nn.ReLU(), nn.LayerNorm(hidden_dim))
        self.recall_proj = nn.Sequential(nn.Linear(recall_dim, 128), nn.ReLU(), nn.LayerNorm(128))
        self.meta_proj = nn.Sequential(nn.Linear(meta_dim, 64), nn.ReLU(), nn.LayerNorm(64))
        self.sid_embs = nn.ModuleList([nn.Embedding(max(1, int(size)), 32) for size in sid_sizes])
        self.sid_proj = nn.Sequential(nn.Linear(32 * len(sid_sizes), 96), nn.ReLU(), nn.LayerNorm(96))
        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim * 4 + 128 + 64 + 96, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.12),
            nn.Linear(hidden_dim, 96),
            nn.ReLU(),
            nn.Linear(96, 1),
        )

    def forward(
        self,
        user_vec: torch.Tensor,
        item_vec: torch.Tensor,
        recall_feat: torch.Tensor,
        meta_feat: torch.Tensor,
        sid_codes: torch.Tensor,
    ) -> torch.Tensor:
        u = self.user_proj(user_vec)
        v = self.item_proj(item_vec)
        r = self.recall_proj(recall_feat)
        m = self.meta_proj(meta_feat)
        sid_parts = [emb(sid_codes[:, idx].clamp(0, emb.num_embeddings - 1)) for idx, emb in enumerate(self.sid_embs)]
        sid = self.sid_proj(torch.cat(sid_parts, dim=1))
        return self.scorer(torch.cat([u, v, u * v, torch.abs(u - v), r, m, sid], dim=1)).squeeze(1)


def _normalize_rows(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32, copy=False)
    norm = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norm, 1e-8)


def _build_user_vectors(split: SplitData, article_vectors: np.ndarray, article_id_to_index: dict[int, int]) -> dict[int, np.ndarray]:
    user_vecs: dict[int, np.ndarray] = {}
    emb_dim = article_vectors.shape[1]
    for row in split.valid_query.itertuples(index=False):
        hist = [int(x) for x in row.history_items][-12:]
        idxs = [article_id_to_index.get(item, 0) for item in hist]
        idxs = [idx for idx in idxs if idx > 0]
        if not idxs:
            user_vecs[int(row.user_id)] = np.zeros(emb_dim, dtype=np.float32)
            continue
        weights = np.linspace(0.35, 1.2, num=len(idxs), dtype=np.float32)
        vec = (article_vectors[idxs] * weights[:, None]).sum(axis=0)
        vec = vec / max(float(np.linalg.norm(vec)), 1e-8)
        user_vecs[int(row.user_id)] = vec.astype(np.float32)
    return user_vecs


def _prefix_match(a: tuple[int, ...] | None, b: tuple[int, ...] | None) -> int:
    if a is None or b is None:
        return 0
    cnt = 0
    for x, y in zip(a, b):
        if x != y:
            break
        cnt += 1
    return cnt


def _build_context_maps(
    split: SplitData,
    article_to_code: dict[int, tuple[int, ...]],
) -> tuple[dict[int, dict[str, float]], dict[int, dict[str, float]], dict[int, tuple[int, ...] | None]]:
    article_meta = split.articles.set_index("article_id")
    stats = (
        split.train_no_label.groupby("click_article_id")
        .agg(article_click_cnt=("user_id", "count"), article_user_cnt=("user_id", "nunique"))
        .rename_axis("article_id")
    )
    article_meta = article_meta.join(stats, how="left").fillna({"article_click_cnt": 0, "article_user_cnt": 0})
    article_ctx = {
        int(aid): {
            "category_id": float(row["category_id"]),
            "created_at_ts": float(row["created_at_ts"]),
            "words_count": float(row["words_count"]),
            "article_click_cnt_log": float(np.log1p(row["article_click_cnt"])),
            "article_user_cnt_log": float(np.log1p(row["article_user_cnt"])),
        }
        for aid, row in article_meta.iterrows()
    }
    article_cat = article_meta["category_id"].astype(int).to_dict()
    article_words = article_meta["words_count"].astype(float).to_dict()
    user_ctx: dict[int, dict[str, float]] = {}
    user_last_code: dict[int, tuple[int, ...] | None] = {}
    for q in split.valid_query.itertuples(index=False):
        hist = [int(x) for x in q.history_items]
        cats = [article_cat.get(item, -1) for item in hist]
        words = [article_words.get(item, 0.0) for item in hist]
        pref_cat = max(set(cats), key=cats.count) if cats else -1
        user_ctx[int(q.user_id)] = {
            "last_ts": float(q.last_click_ts),
            "last_category": float(cats[-1] if cats else -1),
            "pref_category": float(pref_cat),
            "avg_words": float(np.mean(words) if words else 0.0),
        }
        user_last_code[int(q.user_id)] = article_to_code.get(hist[-1]) if hist else None
    return article_ctx, user_ctx, user_last_code


def _meta_frame(
    df: pd.DataFrame,
    article_to_code: dict[int, tuple[int, ...]],
    article_ctx: dict[int, dict[str, float]],
    user_ctx: dict[int, dict[str, float]],
    user_last_code: dict[int, tuple[int, ...] | None],
    code_len: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    sid_codes = np.zeros((len(df), code_len), dtype=np.int64)
    rows = []
    for idx, row in enumerate(df[["user_id", "click_article_id"]].itertuples(index=False)):
        user_id = int(row.user_id)
        aid = int(row.click_article_id)
        code = article_to_code.get(aid, tuple())
        for pos, value in enumerate(code[:code_len]):
            sid_codes[idx, pos] = int(value)
        actx = article_ctx.get(aid, {})
        uctx = user_ctx.get(user_id, {})
        rows.append(
            {
                "article_click_cnt_log": actx.get("article_click_cnt_log", 0.0),
                "article_user_cnt_log": actx.get("article_user_cnt_log", 0.0),
                "article_created_gap_abs_days": abs(actx.get("created_at_ts", 0.0) - uctx.get("last_ts", 0.0)) / (24 * 60 * 60 * 1000),
                "article_words_diff": abs(actx.get("words_count", 0.0) - uctx.get("avg_words", 0.0)),
                "is_last_category_match": float(actx.get("category_id", -1) == uctx.get("last_category", -2)),
                "is_pref_category_match": float(actx.get("category_id", -1) == uctx.get("pref_category", -2)),
                "sid_prefix_last_match": float(_prefix_match(code, user_last_code.get(user_id))),
            }
        )
    return pd.DataFrame(rows, columns=META_FEATURE_COLS).astype(np.float32), sid_codes


def _prepare_arrays(
    df: pd.DataFrame,
    user_vec_map: dict[int, np.ndarray],
    article_vectors: np.ndarray,
    article_id_to_index: dict[int, int],
    recall_mean: pd.Series,
    recall_std: pd.Series,
    meta_mean: pd.Series,
    meta_std: pd.Series,
    article_to_code: dict[int, tuple[int, ...]],
    article_ctx: dict[int, dict[str, float]],
    user_ctx: dict[int, dict[str, float]],
    user_last_code: dict[int, tuple[int, ...] | None],
    code_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    emb_dim = article_vectors.shape[1]
    user_vecs = np.zeros((len(df), emb_dim), dtype=np.float32)
    cand_vecs = np.zeros((len(df), emb_dim), dtype=np.float32)
    for start in range(0, len(df), 250000):
        sub = df.iloc[start : start + 250000]
        user_vecs[start : start + len(sub)] = np.vstack([user_vec_map.get(int(uid), np.zeros(emb_dim, dtype=np.float32)) for uid in sub["user_id"].to_numpy()])
        cand_idx = sub["click_article_id"].astype(int).map(article_id_to_index).fillna(0).astype(np.int32).to_numpy()
        cand_vecs[start : start + len(sub)] = article_vectors[cand_idx]
    recall = df[RECALL_FEATURE_COLS].replace([np.inf, -np.inf], 0).fillna(0).astype(np.float32)
    recall_feats = ((recall - recall_mean) / recall_std.replace(0, 1.0)).fillna(0).to_numpy(np.float32)
    meta, sid_codes = _meta_frame(df, article_to_code, article_ctx, user_ctx, user_last_code, code_len)
    meta_feats = ((meta - meta_mean) / meta_std.replace(0, 1.0)).fillna(0).to_numpy(np.float32)
    return user_vecs, cand_vecs, recall_feats, meta_feats, sid_codes


def _sample_rank_training_df(
    candidates: pd.DataFrame,
    label_df: pd.DataFrame,
    train_users: set[int],
    random_state: int,
    top_neg_per_user: int = 80,
    rand_neg_per_user: int = 20,
) -> pd.DataFrame:
    df = candidates[candidates["user_id"].isin(train_users)].merge(label_df, on="user_id", how="left")
    df["label"] = (df["click_article_id"] == df["label_article_id"]).astype(np.int8)
    pos_df = df[df["label"] == 1].copy()
    neg = df[df["label"] == 0]
    top_neg = neg.sort_values(["user_id", "pred_score"], ascending=[True, False]).groupby("user_id").head(top_neg_per_user)
    rand_neg = neg.sample(frac=1.0, random_state=random_state).groupby("user_id").head(rand_neg_per_user)
    out = pd.concat([pos_df, top_neg, rand_neg], ignore_index=True).drop_duplicates(["user_id", "click_article_id"])
    return out.drop(columns=["label_article_id"])


def _predict_in_chunks(
    model: RecallAwareRanker,
    candidates: pd.DataFrame,
    user_vec_map: dict[int, np.ndarray],
    article_vectors: np.ndarray,
    article_id_to_index: dict[int, int],
    recall_mean: pd.Series,
    recall_std: pd.Series,
    meta_mean: pd.Series,
    meta_std: pd.Series,
    article_to_code: dict[int, tuple[int, ...]],
    article_ctx: dict[int, dict[str, float]],
    user_ctx: dict[int, dict[str, float]],
    user_last_code: dict[int, tuple[int, ...] | None],
    code_len: int,
    device: torch.device,
    chunk_size: int = 300000,
) -> pd.DataFrame:
    rows = []
    model.eval()
    for start in range(0, len(candidates), chunk_size):
        sub = candidates.iloc[start : start + chunk_size].copy()
        arrays = _prepare_arrays(sub, user_vec_map, article_vectors, article_id_to_index, recall_mean, recall_std, meta_mean, meta_std, article_to_code, article_ctx, user_ctx, user_last_code, code_len)
        user_vecs, cand_vecs, recall_feats, meta_feats, sid_codes = arrays
        preds = []
        with torch.no_grad():
            for batch_start in range(0, len(sub), 4096):
                sl = slice(batch_start, batch_start + 4096)
                u = torch.tensor(user_vecs[sl], dtype=torch.float32, device=device)
                v = torch.tensor(cand_vecs[sl], dtype=torch.float32, device=device)
                r = torch.tensor(recall_feats[sl], dtype=torch.float32, device=device)
                m = torch.tensor(meta_feats[sl], dtype=torch.float32, device=device)
                s = torch.tensor(sid_codes[sl], dtype=torch.long, device=device)
                preds.append(torch.sigmoid(model(u, v, r, m, s)).detach().cpu().numpy())
        scored = sub[["user_id", "click_article_id"]].copy()
        scored["pred_score"] = np.concatenate(preds).astype(np.float32)
        rows.append(scored)
        log(f"recall-aware ranker predicted rows={min(start + chunk_size, len(candidates)):,}/{len(candidates):,}")
    return pd.concat(rows, ignore_index=True)


def run_recall_aware_ranker(config: AnalysisConfig, split: SplitData) -> tuple[pd.DataFrame, pd.DataFrame]:
    out_dir = ensure_dir(config.output_dir / "generative")
    merged_path = config.output_dir / "best" / "merged_candidates.csv"
    if not merged_path.exists():
        raise FileNotFoundError(f"Need best merged candidates first: {merged_path}")

    log("recall-aware ranker: loading merged candidates")
    candidates = pd.read_csv(merged_path)
    eval_users = set(split.valid_label["user_id"].astype(int).tolist())
    candidates = candidates[candidates["user_id"].isin(eval_users)].copy()
    users = split.valid_label["user_id"].drop_duplicates().sample(frac=1.0, random_state=config.random_state).tolist()
    split_idx = int(len(users) * (1.0 - config.mode_config.rank_valid_ratio))
    train_users = set(int(x) for x in users[:split_idx])
    valid_users = set(int(x) for x in users[split_idx:])

    needed = set(candidates["click_article_id"].astype(int).unique().tolist())
    for row in split.valid_query.itertuples(index=False):
        needed.update(int(x) for x in row.history_items[-12:])
    log(f"recall-aware ranker: loading embeddings for {len(needed):,} articles")
    article_vectors, article_id_to_index, index_to_article_id = load_article_embeddings(config.root_dir, needed)
    article_vectors = _normalize_rows(article_vectors)
    user_vec_map = _build_user_vectors(split, article_vectors, article_id_to_index)
    article_to_code, _, diagnostics = fit_semantic_ids(config, article_vectors, index_to_article_id)
    max_dedup = int(diagnostics.get("max_collision_size", 1) or 1)
    sid_sizes = list(config.generative.semantic_codebook_sizes) + [max_dedup]
    code_len = len(sid_sizes)
    article_ctx, user_ctx, user_last_code = _build_context_maps(split, article_to_code)
    diagnostics.update({"model_type": "recall-aware neural ranker with SID/meta fusion", "uses_best_recall_candidates": True})
    save_json(diagnostics, out_dir / "recall_aware_ranker_diagnostics.json")

    log("recall-aware ranker: sampling train negatives")
    train_df = _sample_rank_training_df(candidates, split.valid_label, train_users, config.random_state)
    recall_base = train_df[RECALL_FEATURE_COLS].replace([np.inf, -np.inf], 0).fillna(0).astype(np.float32)
    recall_mean = recall_base.mean()
    recall_std = recall_base.std(ddof=0).replace(0, 1.0)
    meta_base, _ = _meta_frame(train_df, article_to_code, article_ctx, user_ctx, user_last_code, code_len)
    meta_mean = meta_base.mean()
    meta_std = meta_base.std(ddof=0).replace(0, 1.0)
    arrays = _prepare_arrays(train_df, user_vec_map, article_vectors, article_id_to_index, recall_mean, recall_std, meta_mean, meta_std, article_to_code, article_ctx, user_ctx, user_last_code, code_len)
    user_vecs, cand_vecs, recall_feats, meta_feats, sid_codes = arrays
    labels = train_df["label"].astype(np.float32).to_numpy()

    device = torch.device("cuda" if config.use_gpu and torch.cuda.is_available() else "cpu")
    model = RecallAwareRanker(article_vectors.shape[1], len(RECALL_FEATURE_COLS), len(META_FEATURE_COLS), sid_sizes).to(device)
    dataset = RecallAwareDataset(user_vecs, cand_vecs, recall_feats, meta_feats, sid_codes, labels)
    loader = DataLoader(dataset, batch_size=4096, shuffle=True)
    pos = max(1.0, float(labels.sum()))
    neg = max(1.0, float(len(labels) - labels.sum()))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg / pos, dtype=torch.float32, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-5)
    model.train()
    for epoch in range(config.mode_config.generative_epochs):
        total = 0.0
        for u, v, r, m, s, y in loader:
            u, v, r, m, s, y = u.to(device), v.to(device), r.to(device), m.to(device), s.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(u, v, r, m, s), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.item())
        log(f"recall-aware ranker epoch={epoch + 1} loss={total / max(1, len(loader)):.6f}")

    valid_candidates = candidates[candidates["user_id"].isin(valid_users)].copy()
    valid_scored = _predict_in_chunks(model, valid_candidates, user_vec_map, article_vectors, article_id_to_index, recall_mean, recall_std, meta_mean, meta_std, article_to_code, article_ctx, user_ctx, user_last_code, code_len, device)
    valid_labels = split.valid_label[split.valid_label["user_id"].isin(valid_users)]
    valid_metric = evaluate_topk(valid_scored, valid_labels)
    all_scored = _predict_in_chunks(model, candidates, user_vec_map, article_vectors, article_id_to_index, recall_mean, recall_std, meta_mean, meta_std, article_to_code, article_ctx, user_ctx, user_last_code, code_len, device)
    final_metric = evaluate_topk(all_scored, split.valid_label)
    metric_df = pd.DataFrame(
        [
            metrics_row("generative", "rank_valid", "recall_aware_neural_ranker_v2", valid_metric),
            metrics_row("generative", "final_refit_style", "recall_aware_neural_ranker_v2", final_metric),
        ]
    )
    save_csv(valid_scored, out_dir / "recall_aware_rank_valid_predictions.csv")
    save_csv(all_scored, out_dir / "recall_aware_rank_predictions.csv")
    save_csv(metric_df, out_dir / "recall_aware_ranker_metrics.csv")
    return metric_df, all_scored
