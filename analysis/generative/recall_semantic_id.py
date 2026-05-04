from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA

from ..config import AnalysisConfig
from ..utils import normalize_rows
from .semantic_id import build_semantic_features


RECALL_PROFILE_COLS = [
    "itemcf_seed_score_norm",
    "itemcf_seed_rr",
    "itemcf_seed_flag",
    "deep_content_score_norm",
    "deep_content_rr",
    "deep_content_flag",
    "global_dayhot_score_norm",
    "global_dayhot_rr",
    "global_dayhot_flag",
    "city_dayhot_score_norm",
    "city_dayhot_rr",
    "city_dayhot_flag",
    "recent3_cold_score_norm",
    "recent3_cold_rr",
    "recent3_cold_flag",
    "source_cnt",
    "score_norm_sum",
    "rr_sum",
    "rank_min",
    "rank_mean",
    "pred_score",
]


class ResidualVectorQuantizer(nn.Module):
    """轻量 RQ-VAE：encoder 输出连续表征，逐层残差量化后由 decoder 重构。"""

    def __init__(self, input_dim: int, latent_dim: int, codebook_sizes: list[int], init_codebooks: list[np.ndarray]) -> None:
        super().__init__()
        # KMeans 初始化发生在输入特征空间；这里先用 identity encoder/decoder 保持空间对齐，
        # 避免随机 MLP 把样本映射到另一个空间后导致码本塌缩。
        if input_dim == latent_dim:
            self.encoder = nn.Identity()
            self.decoder = nn.Identity()
        else:
            self.encoder = nn.Sequential(
                nn.Linear(input_dim, 192),
                nn.ReLU(),
                nn.LayerNorm(192),
                nn.Linear(192, latent_dim),
            )
            self.decoder = nn.Sequential(
                nn.Linear(latent_dim, 192),
                nn.ReLU(),
                nn.LayerNorm(192),
                nn.Linear(192, input_dim),
            )
        self.codebooks = nn.ParameterList()
        for size, init in zip(codebook_sizes, init_codebooks):
            table = np.zeros((size, latent_dim), dtype=np.float32)
            take = min(size, len(init))
            table[:take] = init[:take]
            if take < size:
                table[take:] = np.random.normal(0, 0.02, size=(size - take, latent_dim)).astype(np.float32)
            self.codebooks.append(nn.Parameter(torch.tensor(table, dtype=torch.float32)))

    def quantize(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        residual = z
        quantized_parts = []
        code_indices = []
        commit_loss = z.new_tensor(0.0)
        for codebook in self.codebooks:
            dist = torch.cdist(residual, codebook)
            idx = torch.argmin(dist, dim=1)
            q = codebook[idx]
            quantized_parts.append(q)
            code_indices.append(idx)
            commit_loss = commit_loss + torch.mean((residual.detach() - q) ** 2) + 0.25 * torch.mean((residual - q.detach()) ** 2)
            residual = residual - q
        quantized = torch.stack(quantized_parts, dim=0).sum(dim=0)
        quantized_st = z + (quantized - z).detach()
        return quantized_st, torch.stack(code_indices, dim=1), commit_loss

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        q, codes, commit_loss = self.quantize(z)
        recon = self.decoder(q)
        return recon, codes, commit_loss


def _build_recall_profile(
    candidates: pd.DataFrame,
    article_ids: np.ndarray,
    profile_dim: int = 32,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """把多路召回结果压缩成 article-level 画像，供 SID 量化时使用。

    注意这里不使用验证 label，也不使用 testA；只看某篇文章在召回池中被哪些召回源命中、
    排名是否靠前、跨用户出现频率如何，让语义 ID 同时携带内容语义和协同召回语义。
    """

    use_cols = [col for col in RECALL_PROFILE_COLS if col in candidates.columns]
    if not use_cols:
        return np.zeros((len(article_ids), 0), dtype=np.float32), {"recall_profile_dim": 0}

    work = candidates[["click_article_id", "user_id", *use_cols]].copy()
    work[use_cols] = work[use_cols].replace([np.inf, -np.inf], 0).fillna(0).astype(np.float32)
    grouped = work.groupby("click_article_id", sort=False)
    mean_df = grouped[use_cols].mean().add_suffix("_mean")
    max_df = grouped[use_cols].max().add_suffix("_max")
    cnt_df = grouped.agg(
        recall_user_cnt=("user_id", "nunique"),
        recall_row_cnt=("user_id", "size"),
    )
    profile = pd.concat([mean_df, max_df, np.log1p(cnt_df).astype(np.float32)], axis=1)
    profile = profile.replace([np.inf, -np.inf], 0).fillna(0).astype(np.float32)

    aligned = profile.reindex(article_ids, fill_value=0.0)
    arr = aligned.to_numpy(np.float32)
    mean = arr.mean(axis=0, keepdims=True)
    std = arr.std(axis=0, keepdims=True)
    arr = (arr - mean) / np.maximum(std, 1e-6)

    dim = min(int(profile_dim), arr.shape[1], max(2, arr.shape[0] - 1))
    if dim >= 2 and arr.shape[1] > dim:
        pca = PCA(n_components=dim, whiten=True, random_state=0)
        arr = pca.fit_transform(arr).astype(np.float32)
        explained = float(pca.explained_variance_ratio_.sum())
    else:
        explained = 1.0
    arr = normalize_rows(arr).astype(np.float32)
    return arr, {
        "recall_profile_raw_dim": int(profile.shape[1]),
        "recall_profile_dim": int(arr.shape[1]),
        "recall_profile_pca_explained_variance_ratio_sum": explained,
        "recall_profile_article_coverage": float((aligned.abs().sum(axis=1) > 0).mean()),
    }


def _kmeans_init_codebooks(feats: np.ndarray, layer_sizes: list[int], random_state: int) -> list[np.ndarray]:
    """用 Residual KMeans 初始化 RQ-VAE 的多层码本。"""

    residual = feats.copy()
    init_codebooks: list[np.ndarray] = []
    for level, codebook_size in enumerate(layer_sizes):
        kmeans = MiniBatchKMeans(
            n_clusters=min(codebook_size, max(2, len(residual) // 2)),
            random_state=random_state + 101 + level,
            batch_size=4096,
            n_init="auto",
            max_iter=80,
        )
        code = kmeans.fit_predict(residual)
        centers = kmeans.cluster_centers_.astype(np.float32)
        init_codebooks.append(centers)
        residual = residual - centers[code].astype(np.float32)
    return init_codebooks


def _fit_rqvae_codes(
    feats: np.ndarray,
    layer_sizes: list[int],
    random_state: int,
    use_gpu: bool,
    epochs: int = 8,
) -> tuple[np.ndarray, dict[str, float | int | list[int]]]:
    """训练 RQ-VAE 并导出每个 item 的离散语义码。"""

    torch.manual_seed(random_state)
    np.random.seed(random_state)
    latent_dim = feats.shape[1]
    init_codebooks = _kmeans_init_codebooks(feats, layer_sizes, random_state)
    model = ResidualVectorQuantizer(feats.shape[1], latent_dim, layer_sizes, init_codebooks)
    device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")
    model.to(device)
    data = TensorDataset(torch.tensor(feats, dtype=torch.float32))
    loader = DataLoader(data, batch_size=1024, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=1e-5)
    last_recon = 0.0
    last_commit = 0.0
    model.train()
    for _ in range(epochs):
        total_recon = 0.0
        total_commit = 0.0
        seen = 0
        for (x,) in loader:
            x = x.to(device)
            opt.zero_grad(set_to_none=True)
            recon, _, commit_loss = model(x)
            recon_loss = torch.mean((recon - x) ** 2)
            loss = recon_loss + 0.08 * commit_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_recon += float(recon_loss.item()) * len(x)
            total_commit += float(commit_loss.item()) * len(x)
            seen += len(x)
        last_recon = total_recon / max(1, seen)
        last_commit = total_commit / max(1, seen)

    model.eval()
    code_chunks = []
    with torch.no_grad():
        for (x,) in DataLoader(data, batch_size=4096, shuffle=False):
            _, codes, _ = model(x.to(device))
            code_chunks.append(codes.detach().cpu().numpy().astype(np.int32))
    code_arr = np.vstack(code_chunks)
    usage = [int(len(np.unique(code_arr[:, idx]))) for idx in range(code_arr.shape[1])]
    return code_arr, {
        "sid_builder": "rqvae_with_kmeans_initialization",
        "rqvae_epochs": int(epochs),
        "rqvae_latent_dim": int(latent_dim),
        "rqvae_recon_loss": float(last_recon),
        "rqvae_commit_loss": float(last_commit),
        "layer_unique": usage,
    }


def fit_recall_aware_semantic_ids(
    config: AnalysisConfig,
    article_vectors: np.ndarray,
    index_to_article_id: np.ndarray,
    candidates: pd.DataFrame,
    recall_weight: float = 0.7,
) -> tuple[dict[int, tuple[int, ...]], dict[tuple[int, ...], list[int]], dict[str, float | int | bool | list[int]]]:
    """GRID 风格的召回增强 SID：内容 embedding + 召回画像 -> Residual KMeans -> de-dup token。"""

    content_feats, feature_diag = build_semantic_features(article_vectors)
    article_ids = index_to_article_id[1:].astype(np.int32)
    recall_feats, recall_diag = _build_recall_profile(candidates, article_ids)
    if recall_feats.shape[1] > 0:
        feats = normalize_rows(np.hstack([content_feats, recall_weight * recall_feats])).astype(np.float32)
    else:
        feats = content_feats

    layer_sizes = list(config.generative.semantic_codebook_sizes)
    code_arr, rqvae_diag = _fit_rqvae_codes(feats, layer_sizes, config.random_state, config.use_gpu)

    base_article_to_code: dict[int, tuple[int, ...]] = {}
    base_code_to_articles: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for article_id, code in zip(article_ids.tolist(), code_arr.tolist()):
        tup = tuple(int(x) for x in code)
        base_article_to_code[int(article_id)] = tup
        base_code_to_articles[tup].append(int(article_id))

    article_to_code: dict[int, tuple[int, ...]] = {}
    code_to_articles: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for base_code, bucket_articles in base_code_to_articles.items():
        for idx, article_id in enumerate(sorted(bucket_articles)):
            dedup_code = base_code + (int(idx),)
            article_to_code[int(article_id)] = dedup_code
            code_to_articles[dedup_code].append(int(article_id))

    collisions = [len(v) for v in base_code_to_articles.values()]
    max_collision = int(max(collisions) if collisions else 1)
    diagnostics = {
        "article_count": int(len(article_to_code)),
        "semantic_code_count": int(len(base_code_to_articles)),
        "dedup_code_count": int(len(code_to_articles)),
        "collision_rate": float(sum(c > 1 for c in collisions) / max(1, len(collisions))),
        "max_collision_size": max_collision,
        "semantic_codebook_sizes": layer_sizes,
        "generation_codebook_sizes": layer_sizes + [max_collision],
        "recall_weight": float(recall_weight),
        "sid_feature_type": "rqvae_content_embedding_plus_article_level_recall_profile",
        **feature_diag,
        **recall_diag,
        **rqvae_diag,
    }
    return article_to_code, dict(code_to_articles), diagnostics
