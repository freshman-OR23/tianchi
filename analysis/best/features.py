from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd


ONE_DAY_MS = 24 * 60 * 60 * 1000


def build_user_context(click_df: pd.DataFrame, articles: pd.DataFrame) -> pd.DataFrame:
    merged = click_df.merge(articles, left_on="click_article_id", right_on="article_id", how="left")
    merged = merged.sort_values(["user_id", "click_timestamp"])
    rows = []
    for user_id, group in merged.groupby("user_id", sort=False):
        cats = group["category_id"].fillna(-1).astype(int).tolist()
        counter = Counter(cats)
        pref_cat, pref_cnt = counter.most_common(1)[0]
        rows.append(
            {
                "user_id": int(user_id),
                "hist_len": int(len(group)),
                "unique_article_cnt": int(group["click_article_id"].nunique()),
                "unique_category_cnt": int(group["category_id"].nunique()),
                "user_last_click_ts": int(group["click_timestamp"].iloc[-1]),
                "user_first_click_ts": int(group["click_timestamp"].iloc[0]),
                "user_span_days": float((group["click_timestamp"].iloc[-1] - group["click_timestamp"].iloc[0]) / ONE_DAY_MS),
                "user_avg_words": float(group["words_count"].mean()),
                "user_std_words": float(group["words_count"].std(ddof=0) if len(group) > 1 else 0.0),
                "user_avg_created_ts": float(group["created_at_ts"].mean()),
                "user_last_country": int(group["click_country"].iloc[-1]),
                "user_last_region": int(group["click_region"].iloc[-1]),
                "user_last_os": int(group["click_os"].iloc[-1]),
                "user_last_environment": int(group["click_environment"].iloc[-1]),
                "user_last_device": int(group["click_deviceGroup"].iloc[-1]),
                "user_last_referrer": int(group["click_referrer_type"].iloc[-1]),
                "user_last_category": int(cats[-1]) if cats else -1,
                "user_last2_category": int(cats[-2]) if len(cats) >= 2 else -1,
                "user_pref_category": int(pref_cat),
                "user_pref_category_cnt": int(pref_cnt),
                "user_pref_category_ratio": float(pref_cnt / max(1, len(group))),
            }
        )
    return pd.DataFrame(rows)


def add_labels(candidate_df: pd.DataFrame, label_df: pd.DataFrame) -> pd.DataFrame:
    out = candidate_df.merge(label_df, on="user_id", how="left")
    out["label"] = (out["click_article_id"] == out["label_article_id"]).astype(np.int8)
    return out.drop(columns=["label_article_id"])


def _mean_vec(indices: list[int], article_vectors: np.ndarray) -> np.ndarray:
    valid = [idx for idx in indices if idx > 0]
    if not valid:
        return np.zeros(article_vectors.shape[1], dtype=np.float32)
    vec = article_vectors[valid].mean(axis=0).astype(np.float32)
    return vec / max(float(np.linalg.norm(vec)), 1e-8)


def build_rank_features(
    candidates: pd.DataFrame,
    train_hist: pd.DataFrame,
    articles: pd.DataFrame,
    article_vectors: np.ndarray,
    article_id_to_index: dict[int, int],
    itemcf_sim: dict[int, dict[int, float]],
) -> pd.DataFrame:
    print("[features] building user/article aggregate features", flush=True)
    user_context = build_user_context(train_hist, articles)
    article_stats = (
        train_hist.groupby("click_article_id")
        .agg(article_click_cnt=("user_id", "count"), article_user_cnt=("user_id", "nunique"))
        .reset_index()
        .rename(columns={"click_article_id": "article_id"})
    )
    article_df = articles.merge(article_stats, on="article_id", how="left")
    article_df[["article_click_cnt", "article_user_cnt"]] = article_df[["article_click_cnt", "article_user_cnt"]].fillna(0)
    feat = candidates.merge(user_context, on="user_id", how="left")
    feat = feat.merge(article_df, left_on="click_article_id", right_on="article_id", how="left")
    feat["hist_len_log"] = np.log1p(feat["hist_len"])
    feat["article_click_cnt_log"] = np.log1p(feat["article_click_cnt"])
    feat["article_user_cnt_log"] = np.log1p(feat["article_user_cnt"])
    feat["article_words_diff"] = (feat["words_count"] - feat["user_avg_words"]).abs()
    feat["article_created_gap_days"] = (feat["created_at_ts"] - feat["user_last_click_ts"]) / ONE_DAY_MS
    feat["article_created_gap_abs_days"] = feat["article_created_gap_days"].abs()
    feat["is_last_category_match"] = (feat["category_id"] == feat["user_last_category"]).astype(np.int8)
    feat["is_last2_category_match"] = (feat["category_id"] == feat["user_last2_category"]).astype(np.int8)
    feat["is_pref_category_match"] = (feat["category_id"] == feat["user_pref_category"]).astype(np.int8)
    feat["pref_category_strength"] = feat["user_pref_category_cnt"] / (feat["hist_len"] + 1.0)

    print("[features] building vectorized embedding features", flush=True)
    hist_map = {}
    for user_id, group in train_hist.sort_values(["user_id", "click_timestamp"]).groupby("user_id", sort=False):
        hist_map[int(user_id)] = group["click_article_id"].astype(int).tolist()

    unique_users = feat["user_id"].drop_duplicates().astype(int).to_numpy()
    user_to_code = {int(user_id): idx for idx, user_id in enumerate(unique_users)}
    user_hist_mat = np.zeros((len(unique_users), article_vectors.shape[1]), dtype=np.float32)
    user_last_mat = np.zeros_like(user_hist_mat)
    for user_id, code in user_to_code.items():
        hist = hist_map.get(user_id, [])[-10:]
        hist_indices = [article_id_to_index.get(item, 0) for item in hist]
        user_hist_mat[code] = _mean_vec(hist_indices, article_vectors)
        if hist_indices and hist_indices[-1] > 0:
            user_last_mat[code] = article_vectors[hist_indices[-1]]

    user_codes = feat["user_id"].astype(int).map(user_to_code).fillna(-1).astype(np.int32).to_numpy()
    cand_indices = feat["click_article_id"].astype(int).map(article_id_to_index).fillna(0).astype(np.int32).to_numpy()
    emb_hist = np.zeros(len(feat), dtype=np.float32)
    emb_last1 = np.zeros(len(feat), dtype=np.float32)
    chunk_size = 250000
    for start in range(0, len(feat), chunk_size):
        end = min(start + chunk_size, len(feat))
        cidx = cand_indices[start:end]
        uidx = user_codes[start:end]
        cand_vec = article_vectors[cidx]
        valid_user = uidx >= 0
        if valid_user.any():
            emb_hist[start:end][valid_user] = np.einsum("ij,ij->i", cand_vec[valid_user], user_hist_mat[uidx[valid_user]])
            emb_last1[start:end][valid_user] = np.einsum("ij,ij->i", cand_vec[valid_user], user_last_mat[uidx[valid_user]])

    feat["emb_hist_mean_cos"] = emb_hist
    feat["emb_last1_cos"] = emb_last1
    # full 数据下逐候选查最近三篇 ItemCF 相似度非常慢；候选表里的 ItemCF 召回分数/排名已保留主要协同过滤信号。
    feat["itemcf_last1_sim"] = feat.get("itemcf_seed_score_norm", 0.0)
    feat["itemcf_recent3_sum_sim"] = feat.get("itemcf_seed_score_norm", 0.0)
    feat["score_density"] = feat["score_norm_sum"] / (feat["source_cnt"] + 1.0)
    feat = feat.replace([np.inf, -np.inf], 0).fillna(0)
    print("[features] rank features ready", flush=True)
    return feat
