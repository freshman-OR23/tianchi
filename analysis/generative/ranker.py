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


class RecallAwareDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        user_vecs: np.ndarray,
        cand_vecs: np.ndarray,
        recall_feats: np.ndarray,
        labels: np.ndarray,
    ) -> None:
        self.user_vecs = user_vecs
        self.cand_vecs = cand_vecs
        self.recall_feats = recall_feats
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return (
            torch.tensor(self.user_vecs[idx], dtype=torch.float32),
            torch.tensor(self.cand_vecs[idx], dtype=torch.float32),
            torch.tensor(self.recall_feats[idx], dtype=torch.float32),
            torch.tensor(self.labels[idx], dtype=torch.float32),
        )


class RecallAwareRanker(nn.Module):
    """FFN 融合文章 embedding、用户历史 embedding 和多路召回动态特征。"""

    def __init__(self, emb_dim: int, recall_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.user_proj = nn.Sequential(nn.Linear(emb_dim, hidden_dim), nn.ReLU(), nn.LayerNorm(hidden_dim))
        self.item_proj = nn.Sequential(nn.Linear(emb_dim, hidden_dim), nn.ReLU(), nn.LayerNorm(hidden_dim))
        self.recall_proj = nn.Sequential(nn.Linear(recall_dim, 96), nn.ReLU(), nn.LayerNorm(96))
        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim * 4 + 96, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, user_vec: torch.Tensor, item_vec: torch.Tensor, recall_feat: torch.Tensor) -> torch.Tensor:
        u = self.user_proj(user_vec)
        v = self.item_proj(item_vec)
        r = self.recall_proj(recall_feat)
        x = torch.cat([u, v, u * v, torch.abs(u - v), r], dim=1)
        return self.scorer(x).squeeze(1)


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


def _prepare_arrays(
    df: pd.DataFrame,
    user_vec_map: dict[int, np.ndarray],
    article_vectors: np.ndarray,
    article_id_to_index: dict[int, int],
    recall_mean: pd.Series,
    recall_std: pd.Series,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    emb_dim = article_vectors.shape[1]
    user_vecs = np.zeros((len(df), emb_dim), dtype=np.float32)
    cand_vecs = np.zeros((len(df), emb_dim), dtype=np.float32)
    for start in range(0, len(df), 250000):
        sub = df.iloc[start : start + 250000]
        user_vecs[start : start + len(sub)] = np.vstack([user_vec_map.get(int(uid), np.zeros(emb_dim, dtype=np.float32)) for uid in sub["user_id"].to_numpy()])
        cand_indices = sub["click_article_id"].astype(int).map(article_id_to_index).fillna(0).astype(np.int32).to_numpy()
        cand_vecs[start : start + len(sub)] = article_vectors[cand_indices]
    recall_feats = df[RECALL_FEATURE_COLS].replace([np.inf, -np.inf], 0).fillna(0).astype(np.float32)
    recall_feats = ((recall_feats - recall_mean) / recall_std.replace(0, 1.0)).fillna(0).to_numpy(np.float32)
    return user_vecs, cand_vecs, recall_feats


def _sample_rank_training_df(
    candidates: pd.DataFrame,
    label_df: pd.DataFrame,
    train_users: set[int],
    random_state: int,
    top_neg_per_user: int = 40,
    rand_neg_per_user: int = 20,
) -> pd.DataFrame:
    df = candidates[candidates["user_id"].isin(train_users)].merge(label_df, on="user_id", how="left")
    df["label"] = (df["click_article_id"] == df["label_article_id"]).astype(np.int8)
    pos_df = df[df["label"] == 1].copy()
    top_neg = df[df["label"] == 0].sort_values(["user_id", "pred_score"], ascending=[True, False]).groupby("user_id").head(top_neg_per_user)
    rand_neg = (
        df[df["label"] == 0]
        .sample(frac=1.0, random_state=random_state)
        .groupby("user_id")
        .head(rand_neg_per_user)
    )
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
    device: torch.device,
    chunk_size: int = 300000,
) -> pd.DataFrame:
    rows = []
    model.eval()
    for start in range(0, len(candidates), chunk_size):
        sub = candidates.iloc[start : start + chunk_size].copy()
        user_vecs, cand_vecs, recall_feats = _prepare_arrays(sub, user_vec_map, article_vectors, article_id_to_index, recall_mean, recall_std)
        preds = []
        with torch.no_grad():
            for batch_start in range(0, len(sub), 4096):
                u = torch.tensor(user_vecs[batch_start : batch_start + 4096], dtype=torch.float32, device=device)
                v = torch.tensor(cand_vecs[batch_start : batch_start + 4096], dtype=torch.float32, device=device)
                r = torch.tensor(recall_feats[batch_start : batch_start + 4096], dtype=torch.float32, device=device)
                preds.append(torch.sigmoid(model(u, v, r)).detach().cpu().numpy())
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

    # 保留 SID 诊断，证明该方案仍复用生成式 Semantic ID 资产；排序模型主体使用 embedding+召回特征。
    article_to_code, _, diagnostics = fit_semantic_ids(config, article_vectors, index_to_article_id)
    diagnostics.update({"model_type": "recall-aware neural ranker", "uses_best_recall_candidates": True})
    save_json(diagnostics, out_dir / "recall_aware_ranker_diagnostics.json")

    log("recall-aware ranker: sampling train negatives")
    train_df = _sample_rank_training_df(candidates, split.valid_label, train_users, config.random_state)
    recall_mean = train_df[RECALL_FEATURE_COLS].replace([np.inf, -np.inf], 0).fillna(0).astype(np.float32).mean()
    recall_std = train_df[RECALL_FEATURE_COLS].replace([np.inf, -np.inf], 0).fillna(0).astype(np.float32).std(ddof=0).replace(0, 1.0)
    user_vecs, cand_vecs, recall_feats = _prepare_arrays(train_df, user_vec_map, article_vectors, article_id_to_index, recall_mean, recall_std)
    labels = train_df["label"].astype(np.float32).to_numpy()

    device = torch.device("cuda" if config.use_gpu and torch.cuda.is_available() else "cpu")
    model = RecallAwareRanker(article_vectors.shape[1], len(RECALL_FEATURE_COLS)).to(device)
    dataset = RecallAwareDataset(train_df, user_vecs, cand_vecs, recall_feats, labels)
    loader = DataLoader(dataset, batch_size=4096, shuffle=True)
    pos = max(1.0, float(labels.sum()))
    neg = max(1.0, float(len(labels) - labels.sum()))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg / pos, dtype=torch.float32, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-5)
    model.train()
    for epoch in range(config.mode_config.generative_epochs):
        total = 0.0
        for u, v, r, y in loader:
            u, v, r, y = u.to(device), v.to(device), r.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(u, v, r), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.item())
        log(f"recall-aware ranker epoch={epoch + 1} loss={total / max(1, len(loader)):.6f}")

    valid_candidates = candidates[candidates["user_id"].isin(valid_users)].copy()
    valid_scored = _predict_in_chunks(model, valid_candidates, user_vec_map, article_vectors, article_id_to_index, recall_mean, recall_std, device)
    valid_labels = split.valid_label[split.valid_label["user_id"].isin(valid_users)]
    valid_metric = evaluate_topk(valid_scored, valid_labels)

    all_scored = _predict_in_chunks(model, candidates, user_vec_map, article_vectors, article_id_to_index, recall_mean, recall_std, device)
    final_metric = evaluate_topk(all_scored, split.valid_label)
    metric_df = pd.DataFrame(
        [
            metrics_row("generative", "rank_valid", "recall_aware_neural_ranker", valid_metric),
            metrics_row("generative", "final_refit_style", "recall_aware_neural_ranker", final_metric),
        ]
    )
    save_csv(valid_scored, out_dir / "recall_aware_rank_valid_predictions.csv")
    save_csv(all_scored, out_dir / "recall_aware_rank_predictions.csv")
    save_csv(metric_df, out_dir / "recall_aware_ranker_metrics.csv")
    return metric_df, all_scored
