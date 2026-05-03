from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from ..baseline.itemcf import build_itemcf_similarity, get_hot_articles, recall_itemcf
from ..config import AnalysisConfig
from ..data import SplitData, load_article_embeddings
from ..utils import log, normalize_rows
from .merge import prepare_source_df


def recall_time_window_hot(
    valid_query: pd.DataFrame,
    source_click: pd.DataFrame,
    recall_num: int,
    window_ms: int,
    use_country: bool,
) -> pd.DataFrame:
    rows: list[list[float | int | str]] = []
    global_hot = source_click["click_article_id"].value_counts().index.astype(int).tolist()
    max_query_ts = int(valid_query["last_click_ts"].max()) if not valid_query.empty else int(source_click["click_timestamp"].max())
    recent_click = source_click[source_click["click_timestamp"] >= max_query_ts - window_ms]
    if recent_click.empty:
        recent_click = source_click
    recent_global_hot = recent_click["click_article_id"].value_counts().index.astype(int).tolist()
    country_hot: dict[int, list[int]] = {}
    if use_country:
        for country, group in recent_click.groupby("click_country", sort=False):
            country_hot[int(country)] = group["click_article_id"].value_counts().index.astype(int).tolist()
    for q in valid_query.itertuples(index=False):
        hist_set = set(int(x) for x in q.history_items)
        pool = country_hot.get(int(q.last_country), []) if use_country else recent_global_hot
        if len(pool) < recall_num:
            pool.extend(global_hot)
        seen: set[int] = set()
        rank = 0
        for article_id in pool:
            article_id = int(article_id)
            if article_id in hist_set or article_id in seen:
                continue
            seen.add(article_id)
            rows.append([int(q.user_id), article_id, float(recall_num - rank)])
            rank += 1
            if rank >= recall_num:
                break
    return pd.DataFrame(rows, columns=["user_id", "click_article_id", "pred_score"])


def recall_embedding_cold(
    valid_query: pd.DataFrame,
    article_vectors: np.ndarray,
    article_id_to_index: dict[int, int],
    index_to_article_id: np.ndarray,
    articles: pd.DataFrame,
    recall_num: int,
    knn_topk: int = 100,
) -> pd.DataFrame:
    if len(article_vectors) <= 1:
        return pd.DataFrame(columns=["user_id", "click_article_id", "pred_score"])
    vectors = normalize_rows(article_vectors[1:])
    cat_map = articles.set_index("article_id")["category_id"].astype(int).to_dict()
    rows: list[list[float | int]] = []
    query_vecs, query_meta = [], []
    for q in valid_query.itertuples(index=False):
        hist = [int(x) for x in q.history_items]
        seeds = hist[-3:]
        seed_vecs, weights = [], []
        for seed_pos, seed in enumerate(reversed(seeds)):
            seed_idx = article_id_to_index.get(seed, 0)
            if seed_idx <= 0:
                continue
            seed_vecs.append(article_vectors[seed_idx])
            weights.append(1.0 / (1.0 + seed_pos))
        if not seed_vecs:
            continue
        query_vec = (np.asarray(seed_vecs, dtype=np.float32) * np.asarray(weights, dtype=np.float32)[:, None]).sum(axis=0)
        query_vec = query_vec / max(float(np.linalg.norm(query_vec)), 1e-8)
        query_vecs.append(query_vec)
        query_meta.append((int(q.user_id), set(hist), cat_map.get(seeds[-1] if seeds else -1)))
    if not query_vecs:
        return pd.DataFrame(columns=["user_id", "click_article_id", "pred_score"])
    query_matrix = np.vstack(query_vecs).astype(np.float32)
    topn = min(knn_topk, len(vectors))
    batch_size = 1024
    item_cats = np.asarray([cat_map.get(int(aid), -1) for aid in index_to_article_id[1:]], dtype=np.int32)
    item_ids = index_to_article_id[1:].astype(np.int32)
    for start in range(0, len(query_matrix), batch_size):
        sims = query_matrix[start : start + batch_size] @ vectors.T
        idx_part = np.argpartition(-sims, kth=min(topn - 1, sims.shape[1] - 1), axis=1)[:, :topn]
        for local_row, idxs in enumerate(idx_part):
            row_sims = sims[local_row, idxs]
            order = idxs[np.argsort(-row_sims)]
            user_id, hist_set, seed_cat = query_meta[start + local_row]
            seen: set[int] = set()
            for local_idx in order:
                article_id = int(item_ids[local_idx])
                if article_id in hist_set or article_id in seen:
                    continue
                cat_bonus = 0.25 if seed_cat is not None and item_cats[local_idx] == seed_cat else 0.0
                seen.add(article_id)
                rows.append([user_id, article_id, float(sims[local_row, local_idx] + cat_bonus)])
                if len(seen) >= recall_num:
                    break
    return pd.DataFrame(rows, columns=["user_id", "click_article_id", "pred_score"])


def recall_deep_content(
    valid_query: pd.DataFrame,
    article_vectors: np.ndarray,
    article_id_to_index: dict[int, int],
    index_to_article_id: np.ndarray,
    recall_num: int,
) -> pd.DataFrame:
    """轻量 deepDNN 替代：使用最近历史加权平均向量进行内容近邻召回。"""

    if len(article_vectors) <= 1:
        return pd.DataFrame(columns=["user_id", "click_article_id", "pred_score"])
    item_matrix = normalize_rows(article_vectors[1:])
    rows: list[list[float | int]] = []
    query_vecs, query_meta = [], []
    for q in valid_query.itertuples(index=False):
        hist = [int(x) for x in q.history_items][-12:]
        idxs = [article_id_to_index.get(item, 0) for item in hist]
        idxs = [idx for idx in idxs if idx > 0]
        if not idxs:
            continue
        weights = np.linspace(0.35, 1.2, num=len(idxs), dtype=np.float32)
        query_vec = (article_vectors[idxs] * weights[:, None]).sum(axis=0)
        query_vec = query_vec / max(float(np.linalg.norm(query_vec)), 1e-8)
        query_vecs.append(query_vec)
        query_meta.append((int(q.user_id), set(hist)))
    if not query_vecs:
        return pd.DataFrame(columns=["user_id", "click_article_id", "pred_score"])
    query_matrix = np.vstack(query_vecs).astype(np.float32)
    topn = min(recall_num + 80, len(item_matrix))
    item_ids = index_to_article_id[1:].astype(np.int32)
    batch_size = 1024
    for start in range(0, len(query_matrix), batch_size):
        sims = query_matrix[start : start + batch_size] @ item_matrix.T
        idx_part = np.argpartition(-sims, kth=min(topn - 1, sims.shape[1] - 1), axis=1)[:, :topn]
        for local_row, idxs in enumerate(idx_part):
            order = idxs[np.argsort(-sims[local_row, idxs])]
            user_id, hist_set = query_meta[start + local_row]
            rank = 0
            for local_idx in order:
                article_id = int(item_ids[local_idx])
                if article_id in hist_set:
                    continue
                rows.append([user_id, article_id, float(sims[local_row, local_idx])])
                rank += 1
                if rank >= recall_num:
                    break
    return pd.DataFrame(rows, columns=["user_id", "click_article_id", "pred_score"])


def build_best_sources(config: AnalysisConfig, split: SplitData) -> tuple[list[pd.DataFrame], dict[int, dict[int, float]], np.ndarray, dict[int, int], np.ndarray]:
    out_dir = config.output_dir / "best"
    log("best: building/loading ItemCF similarity")
    sim = build_itemcf_similarity(split.train_no_label, out_dir / f"{config.mode}_best_itemcf.pkl")
    article_created_map = split.articles.set_index("article_id")["created_at_ts"].astype(int).to_dict()
    hot = get_hot_articles(split.train_no_label, config.itemcf.hot_backfill_num)
    all_needed_items = set(split.train_no_label["click_article_id"].astype(int).tolist())
    all_needed_items.update(split.valid_label["label_article_id"].astype(int).tolist())
    log(f"best: loading embeddings for {len(all_needed_items):,} clicked/label articles")
    article_vectors, article_id_to_index, index_to_article_id = load_article_embeddings(config.root_dir, all_needed_items)

    log("best: recall itemcf_seed")
    itemcf_df = prepare_source_df(
        recall_itemcf(
            split.valid_query,
            sim,
            hot,
            sim_topk=config.itemcf.sim_topk,
            recall_num=config.best.itemcf_recall_num,
            history_len=config.itemcf.history_len,
            article_created_map=article_created_map,
            time_decay_days=config.itemcf.time_decay_days,
            source_name="itemcf_seed",
        ),
        "itemcf_seed",
        config.best.itemcf_recall_num,
    )
    log("best: recall deep_content")
    deep_df = prepare_source_df(
        recall_deep_content(split.valid_query, article_vectors, article_id_to_index, index_to_article_id, config.best.deep_recall_num),
        "deep_content",
        config.best.deep_recall_num,
    )
    log("best: recall global_dayhot")
    global_hot_df = prepare_source_df(
        recall_time_window_hot(split.valid_query, split.train_no_label, config.best.global_hot_recall_num, 24 * 60 * 60 * 1000, False),
        "global_dayhot",
        config.best.global_hot_recall_num,
    )
    log("best: recall city_dayhot")
    city_hot_df = prepare_source_df(
        recall_time_window_hot(split.valid_query, split.train_no_label, config.best.city_hot_recall_num, 24 * 60 * 60 * 1000, True),
        "city_dayhot",
        config.best.city_hot_recall_num,
    )
    log("best: recall recent3_cold")
    cold_df = prepare_source_df(
        recall_embedding_cold(
            split.valid_query,
            article_vectors,
            article_id_to_index,
            index_to_article_id,
            split.articles,
            config.best.cold_recall_num,
        ),
        "recent3_cold",
        config.best.cold_recall_num,
    )
    sources = [
        itemcf_df,
        deep_df,
        global_hot_df,
        city_hot_df,
        cold_df,
    ]
    return sources, sim, article_vectors, article_id_to_index, index_to_article_id
