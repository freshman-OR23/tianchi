from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .baseline.itemcf import run_baseline
from .best.pipeline import run_best
from .config import build_config
from .data import build_split
from .generative.grid_ranker import run_grid_recall_transformer_ranker
from .generative.pipeline import run_generative
from .report import build_report
from .utils import log


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run leakage-free offline analysis routes.")
    parser.add_argument("--root-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--mode", choices=["debug", "quick", "full"], default="debug")
    parser.add_argument("--routes", default="baseline,best,generative")
    parser.add_argument("--force-split", action="store_true")
    parser.add_argument("--no-gpu", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    routes = [x.strip() for x in args.routes.split(",") if x.strip()]
    config = build_config(args.root_dir, args.mode, routes, use_gpu=not args.no_gpu)
    split = build_split(config, force=args.force_split)
    metric_frames = []
    if "baseline" in config.routes:
        metric_frames.append(run_baseline(config, split))
    if "best" in config.routes:
        metric_frames.append(run_best(config, split))
    if "generative" in config.routes:
        gen_metrics, _ = run_generative(config, split)
        metric_frames.append(gen_metrics)
    if "grid" in config.routes:
        grid_metrics, _ = run_grid_recall_transformer_ranker(config, split)
        metric_frames.append(grid_metrics)
    metrics = pd.concat(metric_frames, ignore_index=True) if metric_frames else pd.DataFrame()
    build_report(config, metrics)
    log("analysis run finished")


if __name__ == "__main__":
    main()
