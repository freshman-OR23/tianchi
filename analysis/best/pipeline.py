from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import AnalysisConfig
from ..data import SplitData
from ..metrics import evaluate_topk, metrics_row
from ..utils import ensure_dir, log, save_csv
from .features import add_labels, build_rank_features
from .merge import merge_multi_source
from .rank import predict, split_rank_users, train_best_ranker
from .recall import build_best_sources


def run_best(config: AnalysisConfig, split: SplitData) -> pd.DataFrame:
    out_dir = ensure_dir(config.output_dir / "best")
    sources, itemcf_sim, article_vectors, article_id_to_index, _ = build_best_sources(config, split)
    metric_rows = []
    for source_df in sources:
        if source_df.empty:
            continue
        source_name = str(source_df["source"].iloc[0])
        metric = evaluate_topk(source_df[["user_id", "click_article_id", "pred_score"]], split.valid_label)
        metric_rows.append(metrics_row("best", "single_recall", source_name, metric))
        save_csv(source_df, out_dir / f"recall_{source_name}.csv")

    merged = merge_multi_source(sources)
    merged_metric = evaluate_topk(merged[["user_id", "click_article_id", "pred_score"]], split.valid_label)
    metric_rows.append(metrics_row("best", "merged_dedup", "merged_heuristic", merged_metric))
    save_csv(merged, out_dir / "merged_candidates.csv")

    train_hist = split.train_no_label
    feature_df = build_rank_features(merged, train_hist, split.articles, article_vectors, article_id_to_index, itemcf_sim)
    labeled = add_labels(feature_df, split.valid_label)
    rank_train, rank_valid = split_rank_users(labeled, config.mode_config.rank_valid_ratio, config.random_state)

    def eval_rank(scored_df: pd.DataFrame):
        valid_labels = split.valid_label[split.valid_label["user_id"].isin(set(scored_df["user_id"].astype(int).tolist()))]
        return evaluate_topk(scored_df, valid_labels)

    rank_metrics, model, best_name, feature_cols = train_best_ranker(rank_train, rank_valid, eval_rank)
    rank_metrics.insert(0, "route", "best")
    rank_metrics.insert(1, "stage", "rank_valid")
    rank_metrics = rank_metrics.rename(columns={"model": "source"})
    metric_rows.extend(rank_metrics.to_dict(orient="records"))
    save_csv(rank_metrics, out_dir / "rank_validation_metrics.csv")

    scored = merged[["user_id", "click_article_id"]].copy()
    scored["pred_score"] = predict(model, feature_df[feature_cols].fillna(0).astype(np.float32)).astype(np.float32)
    final_metric = evaluate_topk(scored, split.valid_label)
    metric_rows.append(metrics_row("best", "final_rank", best_name, final_metric))
    save_csv(scored, out_dir / "final_rank_predictions.csv")

    all_metrics = pd.DataFrame(metric_rows)
    save_csv(all_metrics, out_dir / "best_metrics.csv")
    log(f"best final model={best_name}, mrr@5={final_metric['mrr@5']:.6f}")
    return all_metrics

