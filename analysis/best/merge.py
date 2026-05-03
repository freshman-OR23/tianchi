from __future__ import annotations

import numpy as np
import pandas as pd

from ..utils import min_max_norm_by_user


def prepare_source_df(df: pd.DataFrame, source_name: str, recall_num: int) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["user_id", "click_article_id", "pred_score", "rank", "score_norm", "rr", "source"])
    out = df.sort_values(["user_id", "pred_score", "click_article_id"], ascending=[True, False, True]).copy()
    out["rank"] = out.groupby("user_id").cumcount() + 1
    out = out[out["rank"] <= recall_num].copy()
    out["score_norm"] = min_max_norm_by_user(out, "pred_score", "score_norm").astype(np.float32)
    out["rr"] = (1.0 / out["rank"]).astype(np.float32)
    out["source"] = source_name
    return out


def merge_multi_source(source_dfs: list[pd.DataFrame]) -> pd.DataFrame:
    merged = None
    names: list[str] = []
    for source_df in source_dfs:
        if source_df.empty:
            continue
        name = str(source_df["source"].iloc[0])
        names.append(name)
        tmp = source_df[["user_id", "click_article_id", "pred_score", "score_norm", "rank", "rr"]].copy()
        tmp = tmp.rename(
            columns={
                "pred_score": f"{name}_score",
                "score_norm": f"{name}_score_norm",
                "rank": f"{name}_rank",
                "rr": f"{name}_rr",
            }
        )
        tmp[f"{name}_flag"] = 1
        merged = tmp if merged is None else merged.merge(tmp, on=["user_id", "click_article_id"], how="outer")
    if merged is None:
        return pd.DataFrame(columns=["user_id", "click_article_id", "pred_score"])
    flag_cols = [f"{name}_flag" for name in names]
    score_cols = [f"{name}_score" for name in names]
    norm_cols = [f"{name}_score_norm" for name in names]
    rank_cols = [f"{name}_rank" for name in names]
    rr_cols = [f"{name}_rr" for name in names]
    merged[flag_cols] = merged[flag_cols].fillna(0).astype(np.int8)
    merged[score_cols] = merged[score_cols].fillna(0.0).astype(np.float32)
    merged[norm_cols] = merged[norm_cols].fillna(0.0).astype(np.float32)
    merged[rank_cols] = merged[rank_cols].fillna(999.0).astype(np.float32)
    merged[rr_cols] = merged[rr_cols].fillna(0.0).astype(np.float32)
    merged["source_cnt"] = merged[flag_cols].sum(axis=1).astype(np.int16)
    merged["score_sum"] = merged[score_cols].sum(axis=1).astype(np.float32)
    merged["score_norm_sum"] = merged[norm_cols].sum(axis=1).astype(np.float32)
    merged["rr_sum"] = merged[rr_cols].sum(axis=1).astype(np.float32)
    merged["rank_min"] = merged[rank_cols].min(axis=1).astype(np.float32)
    merged["rank_mean"] = merged[rank_cols].mean(axis=1).astype(np.float32)
    merged["pred_score"] = (
        merged["score_norm_sum"] + 0.25 * merged["rr_sum"] + 0.05 * merged["source_cnt"] - 0.001 * merged["rank_min"]
    ).astype(np.float32)
    return merged

