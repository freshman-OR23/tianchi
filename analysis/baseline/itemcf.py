from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import AnalysisConfig
from ..data import SplitData
from ..metrics import evaluate_topk, metrics_row
from ..utils import ensure_dir, load_pickle, log, save_csv, save_pickle


def build_user_hist(click_df: pd.DataFrame) -> dict[int, list[tuple[int, int]]]:
    hist: dict[int, list[tuple[int, int]]] = {}
    sorted_df = click_df.sort_values(["user_id", "click_timestamp", "click_article_id"])
    for user_id, group in sorted_df.groupby("user_id", sort=False):
        hist[int(user_id)] = list(zip(group["click_article_id"].astype(int), group["click_timestamp"].astype(int)))
    return hist


def get_hot_articles(click_df: pd.DataFrame, topk: int) -> list[int]:
    return click_df["click_article_id"].value_counts().index[:topk].astype(int).tolist()


def build_itemcf_similarity(click_df: pd.DataFrame, cache_path: Path | None = None, force: bool = False) -> dict[int, dict[int, float]]:
    if cache_path is not None and cache_path.exists() and not force:
        return load_pickle(cache_path)
    log("Building ItemCF similarity from train_no_label only")
    user_hist = build_user_hist(click_df)
    i2i: dict[int, dict[int, float]] = {}
    item_cnt: defaultdict[int, int] = defaultdict(int)
    total = len(user_hist)
    report_every = max(1, total // 20)
    for idx, (_, item_time_list) in enumerate(user_hist.items(), start=1):
        if idx % report_every == 0 or idx == total:
            log(f"ItemCF sim progress: {idx:,}/{total:,} users")
        item_num = len(item_time_list)
        if item_num <= 1:
            continue
        for item_i, _ in item_time_list:
            item_cnt[int(item_i)] += 1
            i2i.setdefault(int(item_i), {})
            for item_j, _ in item_time_list:
                if item_i == item_j:
                    continue
                i2i[int(item_i)].setdefault(int(item_j), 0.0)
                i2i[int(item_i)][int(item_j)] += 1.0 / math.log(item_num + 1)
    sim: dict[int, dict[int, float]] = {}
    for item_i, related in i2i.items():
        sim[item_i] = {}
        for item_j, score in related.items():
            sim[item_i][item_j] = score / math.sqrt(item_cnt[item_i] * item_cnt[item_j])
    if cache_path is not None:
        save_pickle(sim, cache_path)
    return sim


def recall_itemcf(
    valid_query: pd.DataFrame,
    i2i_sim: dict[int, dict[int, float]],
    hot_articles: list[int],
    sim_topk: int,
    recall_num: int,
    history_len: int = 0,
    article_created_map: dict[int, int] | None = None,
    time_decay_days: float = 0.0,
    source_name: str = "itemcf",
) -> pd.DataFrame:
    rows: list[list[float | int | str]] = []
    one_day_ms = 24 * 60 * 60 * 1000
    for query in valid_query.itertuples(index=False):
        user_id = int(query.user_id)
        history_items = [int(x) for x in query.history_items]
        history_timestamps = [int(x) for x in query.history_timestamps]
        if history_len > 0:
            history_items = history_items[-history_len:]
            history_timestamps = history_timestamps[-history_len:]
        hist_set = set(history_items)
        item_rank: defaultdict[int, float] = defaultdict(float)
        for loc, item_i in enumerate(reversed(history_items)):
            related = sorted(i2i_sim.get(item_i, {}).items(), key=lambda x: x[1], reverse=True)[:sim_topk]
            loc_weight = 1.0 / (1.0 + loc)
            for item_j, sim_score in related:
                if item_j in hist_set:
                    continue
                score = sim_score * loc_weight
                if article_created_map is not None and time_decay_days > 0:
                    created_i = article_created_map.get(item_i)
                    created_j = article_created_map.get(item_j)
                    if created_i is not None and created_j is not None:
                        gap_days = abs(created_i - created_j) / one_day_ms
                        score *= math.exp(-gap_days / time_decay_days)
                item_rank[int(item_j)] += float(score)
        if len(item_rank) < recall_num:
            for idx, hot_item in enumerate(hot_articles):
                hot_item = int(hot_item)
                if hot_item in hist_set or hot_item in item_rank:
                    continue
                item_rank[hot_item] = -100.0 - idx
                if len(item_rank) >= recall_num:
                    break
        for rank, (article_id, score) in enumerate(sorted(item_rank.items(), key=lambda x: x[1], reverse=True)[:recall_num], start=1):
            rows.append([user_id, int(article_id), float(score), rank, source_name])
    return pd.DataFrame(rows, columns=["user_id", "click_article_id", "pred_score", "rank", "source"])


def run_baseline(config: AnalysisConfig, split: SplitData) -> pd.DataFrame:
    out_dir = ensure_dir(config.output_dir / "baseline")
    sim_path = out_dir / f"{config.mode}_itemcf_sim.pkl"
    sim = build_itemcf_similarity(split.train_no_label, sim_path)
    hot = get_hot_articles(split.train_no_label, config.itemcf.hot_backfill_num)
    preds = recall_itemcf(
        valid_query=split.valid_query,
        i2i_sim=sim,
        hot_articles=hot,
        sim_topk=config.itemcf.sim_topk,
        recall_num=max(config.itemcf.recall_num, 10),
        source_name="baseline_itemcf",
    )
    metric = evaluate_topk(preds, split.valid_label)
    rows = pd.DataFrame([metrics_row("baseline", "final", "baseline_itemcf", metric)])
    save_csv(preds, out_dir / "baseline_itemcf_predictions.csv")
    save_csv(rows, out_dir / "baseline_itemcf_metrics.csv")
    return rows

