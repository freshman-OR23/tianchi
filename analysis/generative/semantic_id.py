from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA

from ..config import AnalysisConfig
from ..utils import normalize_rows


def build_semantic_features(article_vectors: np.ndarray, whitening_dim: int = 128) -> tuple[np.ndarray, dict[str, float | int | bool]]:
    """GRID 风格：比赛 article embedding -> L2 norm -> PCA whitening -> L2 norm。

    whitening 用来削弱 embedding 中过强主成分，避免 KMeans 被少数方向支配。
    """

    base = normalize_rows(article_vectors[1:]).astype(np.float32)
    dim = min(int(whitening_dim), base.shape[1], max(2, base.shape[0] - 1))
    if dim < 2:
        return base, {"whitening": False, "whitening_dim": 0}
    pca = PCA(n_components=dim, whiten=True, random_state=0)
    whitened = pca.fit_transform(base).astype(np.float32)
    whitened = normalize_rows(whitened).astype(np.float32)
    return whitened, {
        "whitening": True,
        "whitening_dim": int(dim),
        "pca_explained_variance_ratio_sum": float(pca.explained_variance_ratio_.sum()),
    }


def fit_semantic_ids(
    config: AnalysisConfig,
    article_vectors: np.ndarray,
    index_to_article_id: np.ndarray,
) -> tuple[dict[int, tuple[int, ...]], dict[tuple[int, ...], list[int]], dict[str, float]]:
    feats, feature_diag = build_semantic_features(article_vectors)
    residual = feats.copy()
    codes = []
    layer_sizes = list(config.generative.semantic_codebook_sizes)
    for level, codebook_size in enumerate(layer_sizes):
        kmeans = MiniBatchKMeans(
            n_clusters=min(codebook_size, max(2, len(residual) // 2)),
            random_state=config.random_state + level,
            batch_size=4096,
            n_init="auto",
            max_iter=80,
        )
        code = kmeans.fit_predict(residual)
        codes.append(code.astype(np.int32))
        residual = residual - kmeans.cluster_centers_[code].astype(np.float32)
    code_arr = np.vstack(codes).T

    article_to_code: dict[int, tuple[int, ...]] = {}
    code_to_articles: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for article_id, code in zip(index_to_article_id[1:].tolist(), code_arr.tolist()):
        tup = tuple(int(x) for x in code)
        article_to_code[int(article_id)] = tup
        code_to_articles[tup].append(int(article_id))

    # GRID 里会额外追加一位去重 ID。这里按每个 SID 碰撞桶内排序后补充最后一位，保证每个 item 唯一。
    dedup_article_to_code: dict[int, tuple[int, ...]] = {}
    dedup_code_to_articles: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for base_code, article_ids in code_to_articles.items():
        article_ids = sorted(article_ids)
        for idx, article_id in enumerate(article_ids):
            dedup_code = base_code + (int(idx),)
            dedup_article_to_code[int(article_id)] = dedup_code
            dedup_code_to_articles[dedup_code].append(int(article_id))

    collisions = [len(v) for v in code_to_articles.values()]
    dedup_codebook_size = int(max(collisions) if collisions else 1)
    diagnostics = {
        "article_count": int(len(article_to_code)),
        "semantic_code_count": int(len(code_to_articles)),
        "dedup_code_count": int(len(dedup_code_to_articles)),
        "collision_rate": float(sum(c > 1 for c in collisions) / max(1, len(collisions))),
        "max_collision_size": int(max(collisions) if collisions else 0),
        "semantic_codebook_sizes": list(layer_sizes),
        "generation_codebook_sizes": list(layer_sizes) + [dedup_codebook_size],
        **feature_diag,
    }
    return dedup_article_to_code, dict(dedup_code_to_articles), diagnostics
