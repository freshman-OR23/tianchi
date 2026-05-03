from __future__ import annotations

import json
import pickle
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def log(message: str) -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now}] {message}", flush=True)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_csv(df: pd.DataFrame, path: Path) -> None:
    ensure_dir(path.parent)
    df.to_csv(path, index=False)
    log(f"Saved csv: {path}")


def save_json(data: dict[str, Any], path: Path) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"Saved json: {path}")


def save_text(text: str, path: Path) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")
    log(f"Saved text: {path}")


def save_pickle(obj: Any, path: Path) -> None:
    ensure_dir(path.parent)
    with path.open("wb") as file:
        pickle.dump(obj, file, protocol=pickle.HIGHEST_PROTOCOL)
    log(f"Saved pickle: {path}")


def load_pickle(path: Path) -> Any:
    with path.open("rb") as file:
        return pickle.load(file)


def min_max_norm_by_user(df: pd.DataFrame, score_col: str, out_col: str) -> pd.Series:
    grp = df.groupby("user_id")[score_col]
    score_min = grp.transform("min")
    score_max = grp.transform("max")
    denom = (score_max - score_min).replace(0, np.nan)
    return ((df[score_col] - score_min) / denom).fillna(1.0)


def normalize_rows(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32, copy=False)
    norm = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norm, 1e-8)

