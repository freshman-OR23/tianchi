from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

try:
    from lightgbm import LGBMClassifier, LGBMRanker
except ImportError:  # pragma: no cover
    LGBMClassifier = None
    LGBMRanker = None

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover
    XGBClassifier = None


def select_feature_cols(df: pd.DataFrame) -> list[str]:
    exclude = {"user_id", "click_article_id", "label", "article_id", "click_country", "click_region"}
    cols = []
    for col in df.columns:
        if col in exclude or col.endswith("_article_id"):
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
    return cols


def split_rank_users(df: pd.DataFrame, valid_ratio: float, random_state: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    users = df["user_id"].drop_duplicates().sample(frac=1.0, random_state=random_state).tolist()
    split = int(len(users) * (1.0 - valid_ratio))
    train_users = set(users[:split])
    return df[df["user_id"].isin(train_users)].copy(), df[~df["user_id"].isin(train_users)].copy()


def _model_defs(train_df: pd.DataFrame):
    pos = max(1, int(train_df["label"].sum()))
    neg = max(1, int(len(train_df) - pos))
    defs = []
    if LGBMRanker is not None:
        defs.append(("lightgbm_ranker", LGBMRanker(objective="lambdarank", metric="ndcg", n_estimators=260, learning_rate=0.05, num_leaves=63, random_state=2024, verbose=-1)))
    if LGBMClassifier is not None:
        defs.append(("lightgbm", LGBMClassifier(n_estimators=260, learning_rate=0.05, num_leaves=63, random_state=2024, is_unbalance=True, verbose=-1)))
    if XGBClassifier is not None:
        defs.append(("xgboost", XGBClassifier(n_estimators=260, learning_rate=0.05, max_depth=6, eval_metric="logloss", random_state=2024, tree_method="hist", scale_pos_weight=neg / pos)))
    defs.append(("hist_gbdt", HistGradientBoostingClassifier(max_iter=160, learning_rate=0.05, max_leaf_nodes=63, random_state=2024)))
    defs.append(("random_forest", RandomForestClassifier(n_estimators=180, max_depth=14, min_samples_leaf=2, random_state=2024, n_jobs=-1, class_weight="balanced_subsample")))
    return defs


def _fit(name: str, model, train_df: pd.DataFrame, feature_cols: list[str]):
    fit_df = train_df.sort_values(["user_id", "click_article_id"]).reset_index(drop=True) if name.endswith("_ranker") else train_df
    x = fit_df[feature_cols].fillna(0).astype(np.float32)
    y = fit_df["label"].astype(np.int8)
    if name.endswith("_ranker"):
        group = fit_df.groupby("user_id").size().to_numpy()
        model.fit(x, y, group=group)
    else:
        model.fit(x, y)
    return model


def predict(model, x):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    return model.predict(x)


def train_best_ranker(train_df: pd.DataFrame, valid_df: pd.DataFrame, metric_func) -> tuple[pd.DataFrame, object, str, list[str]]:
    feature_cols = select_feature_cols(train_df)
    valid_base = valid_df[["user_id", "click_article_id"]].copy()
    rows = []
    fitted_models = {}
    for name, model in _model_defs(train_df):
        fitted = _fit(name, model, train_df, feature_cols)
        pred = predict(fitted, valid_df[feature_cols].fillna(0).astype(np.float32))
        scored = valid_base.copy()
        scored["pred_score"] = pred.astype(np.float32)
        metric = metric_func(scored)
        rows.append({"model": name, **metric})
        fitted_models[name] = fitted
    metric_df = pd.DataFrame(rows).sort_values(["mrr@5", "hit_rate@5", "model"], ascending=[False, False, True]).reset_index(drop=True)
    best_name = str(metric_df.iloc[0]["model"])
    final_model = _fit(best_name, dict(_model_defs(train_df))[best_name], pd.concat([train_df, valid_df], ignore_index=True), feature_cols)
    return metric_df, final_model, best_name, feature_cols

