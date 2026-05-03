from __future__ import annotations

import numpy as np
import pandas as pd


METRIC_KS = (5, 10)


def evaluate_topk(
    scored_df: pd.DataFrame,
    label_df: pd.DataFrame,
    ks: tuple[int, ...] = METRIC_KS,
    score_col: str = "pred_score",
) -> dict[str, float | int]:
    """按单标签 last-click 口径计算 HitRate@K 和 MRR@K。"""

    if scored_df.empty:
        result: dict[str, float | int] = {
            "user_count": int(label_df["user_id"].nunique()),
            "candidate_rows": 0,
            "candidate_users": 0,
            "candidate_items_per_user_mean": 0.0,
            "users_with_less_than_10": int(label_df["user_id"].nunique()),
        }
        for k in ks:
            result[f"hit_rate@{k}"] = 0.0
            result[f"mrr@{k}"] = 0.0
        return result

    ranked = scored_df.sort_values(["user_id", score_col, "click_article_id"], ascending=[True, False, True]).copy()
    ranked["rank"] = ranked.groupby("user_id").cumcount() + 1
    max_k = max(ks)
    top_df = ranked[ranked["rank"] <= max_k][["user_id", "click_article_id", "rank"]]
    merged = label_df[["user_id", "label_article_id"]].merge(
        top_df,
        left_on=["user_id", "label_article_id"],
        right_on=["user_id", "click_article_id"],
        how="left",
    )
    result = {
        "user_count": int(label_df["user_id"].nunique()),
        "candidate_rows": int(len(scored_df)),
        "candidate_users": int(scored_df["user_id"].nunique()),
        "candidate_items_per_user_mean": float(scored_df.groupby("user_id")["click_article_id"].nunique().mean()),
    }
    per_user_counts = scored_df.groupby("user_id")["click_article_id"].nunique()
    result["users_with_less_than_10"] = int((per_user_counts < 10).sum() + (label_df["user_id"].nunique() - per_user_counts.size))
    for k in ks:
        hit = merged["rank"].notna() & (merged["rank"] <= k)
        result[f"hit_rate@{k}"] = float(hit.mean())
        reciprocal = np.where(hit, 1.0 / merged["rank"].astype(float), 0.0)
        result[f"mrr@{k}"] = float(np.mean(reciprocal))
    return result


def metrics_row(route: str, stage: str, source: str, metrics: dict[str, float | int]) -> dict[str, float | int | str]:
    row: dict[str, float | int | str] = {"route": route, "stage": stage, "source": source}
    row.update(metrics)
    return row

