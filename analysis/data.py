from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import AnalysisConfig
from .utils import ensure_dir, log, save_json, save_pickle


CLICK_DTYPES = {
    "user_id": np.int32,
    "click_article_id": np.int32,
    "click_timestamp": np.int64,
    "click_environment": np.int16,
    "click_deviceGroup": np.int16,
    "click_os": np.int16,
    "click_country": np.int16,
    "click_region": np.int16,
    "click_referrer_type": np.int16,
}

ARTICLE_DTYPES = {
    "article_id": np.int32,
    "category_id": np.int32,
    "created_at_ts": np.int64,
    "words_count": np.int32,
}


@dataclass
class SplitData:
    train_click: pd.DataFrame
    train_no_label: pd.DataFrame
    valid_query: pd.DataFrame
    valid_label: pd.DataFrame
    articles: pd.DataFrame
    manifest: dict


def load_train_and_articles(root_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    log("Loading train_click_log.csv and articles.csv")
    train_click = pd.read_csv(root_dir / "train_click_log.csv", dtype=CLICK_DTYPES)
    articles = pd.read_csv(root_dir / "articles.csv", dtype=ARTICLE_DTYPES)
    train_click = train_click.sort_values(["user_id", "click_timestamp", "click_article_id"]).reset_index(drop=True)
    return train_click, articles


def _limit_users(train_click: pd.DataFrame, max_users: int, random_state: int) -> pd.DataFrame:
    if max_users <= 0:
        return train_click
    users = train_click["user_id"].drop_duplicates()
    if len(users) <= max_users:
        return train_click
    sampled = set(users.sample(n=max_users, random_state=random_state).astype(int).tolist())
    return train_click[train_click["user_id"].isin(sampled)].copy()


def build_split(config: AnalysisConfig, force: bool = False) -> SplitData:
    ensure_dir(config.split_dir)
    split_pickle = config.split_dir / f"{config.mode}_split.pkl"
    if split_pickle.exists() and not force:
        import pickle

        with split_pickle.open("rb") as file:
            log(f"Loading cached split: {split_pickle}")
            return pickle.load(file)

    train_click, articles = load_train_and_articles(config.root_dir)
    train_click = _limit_users(train_click, config.mode_config.max_users, config.random_state)
    user_counts = train_click.groupby("user_id").size()
    eligible_users = user_counts[user_counts >= 2].index.to_series().sample(frac=1.0, random_state=config.random_state)
    valid_count = min(config.mode_config.valid_user_count, len(eligible_users))
    valid_users = set(eligible_users.iloc[:valid_count].astype(int).tolist())

    sorted_click = train_click.sort_values(["user_id", "click_timestamp", "click_article_id"]).copy()
    sorted_click["_row_in_user"] = sorted_click.groupby("user_id").cumcount()
    sorted_click["_user_size"] = sorted_click.groupby("user_id")["click_article_id"].transform("size")
    is_valid_label = sorted_click["user_id"].isin(valid_users) & (sorted_click["_row_in_user"] == sorted_click["_user_size"] - 1)

    label_rows = sorted_click[is_valid_label].copy()
    valid_label = label_rows[["user_id", "click_article_id"]].rename(columns={"click_article_id": "label_article_id"}).reset_index(drop=True)
    train_no_label = sorted_click[~is_valid_label].drop(columns=["_row_in_user", "_user_size"]).copy()

    query_rows = []
    valid_hist = train_no_label[train_no_label["user_id"].isin(valid_users)].sort_values(["user_id", "click_timestamp"])
    for user_id, group in valid_hist.groupby("user_id", sort=False):
        items = group["click_article_id"].astype(int).tolist()
        times = group["click_timestamp"].astype(int).tolist()
        if not items:
            continue
        last = group.iloc[-1]
        query_rows.append(
            {
                "user_id": int(user_id),
                "history_items": items,
                "history_timestamps": times,
                "last_click_ts": int(last["click_timestamp"]),
                "last_article_id": int(last["click_article_id"]),
                "last_country": int(last["click_country"]),
                "last_region": int(last["click_region"]),
                "last_os": int(last["click_os"]),
                "last_environment": int(last["click_environment"]),
                "last_device": int(last["click_deviceGroup"]),
                "last_referrer": int(last["click_referrer_type"]),
            }
        )
    valid_query = pd.DataFrame(query_rows)
    valid_label = valid_label[valid_label["user_id"].isin(set(valid_query["user_id"].astype(int).tolist()))].reset_index(drop=True)

    manifest = {
        "mode": config.mode,
        "random_state": config.random_state,
        "train_click_rows_loaded": int(len(train_click)),
        "train_no_label_rows": int(len(train_no_label)),
        "total_users_loaded": int(train_click["user_id"].nunique()),
        "valid_users": int(valid_label["user_id"].nunique()),
        "label_policy": "last_click_per_valid_user_from_train_click_log",
        "testA_used_for_training": False,
        "testA_used_for_metrics": False,
        "leakage_note": "testA_click_log.csv is not read by analysis/data.py for training or metrics.",
    }
    save_json(manifest, config.split_dir / "split_manifest.json")
    save_pickle(SplitData(train_click, train_no_label, valid_query, valid_label, articles, manifest), split_pickle)
    valid_query.to_pickle(config.split_dir / "valid_query.pkl")
    valid_label.to_pickle(config.split_dir / "valid_label.pkl")
    train_no_label.to_pickle(config.split_dir / "train_no_label.pkl")
    log(f"Split built: valid_users={manifest['valid_users']:,}, train_no_label_rows={manifest['train_no_label_rows']:,}")
    return SplitData(train_click, train_no_label, valid_query, valid_label, articles, manifest)


def load_article_embeddings(
    root_dir: Path,
    article_ids: set[int],
    chunksize: int = 50000,
) -> tuple[np.ndarray, dict[int, int], np.ndarray]:
    """按需读取文章 embedding，返回带 padding 的矩阵。"""

    emb_path = root_dir / "articles_emb.csv"
    vectors: list[np.ndarray] = [np.zeros(250, dtype=np.float32)]
    ids: list[int] = [0]
    for chunk in pd.read_csv(emb_path, chunksize=chunksize):
        chunk = chunk[chunk["article_id"].isin(article_ids)]
        if chunk.empty:
            continue
        emb_cols = [col for col in chunk.columns if col != "article_id"]
        ids.extend(chunk["article_id"].astype(int).tolist())
        vectors.extend(chunk[emb_cols].astype(np.float32).to_numpy())
    matrix = np.vstack(vectors).astype(np.float32)
    article_id_to_index = {int(article_id): idx for idx, article_id in enumerate(ids) if idx > 0}
    return matrix, article_id_to_index, np.asarray(ids, dtype=np.int32)

