from __future__ import annotations

import math

import pandas as pd

from .config import AnalysisConfig
from .utils import ensure_dir, save_csv, save_text


def _fmt(value) -> str:
    """把指标值格式化成报告里稳定可读的文本。"""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except TypeError:
        pass
    if isinstance(value, float):
        if math.isfinite(value):
            return f"{value:.6f}"
        return ""
    return str(value)


def _escape_md(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", "<br>")


def _dataframe_to_markdown(df: pd.DataFrame) -> str:
    """避免 pandas.to_markdown 对 tabulate 的额外依赖。"""
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(_escape_md(str(col)) for col in cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(_escape_md(_fmt(row[col])) for col in cols) + " |")
    return "\n".join(lines)


def build_report(config: AnalysisConfig, metrics_df: pd.DataFrame) -> None:
    report_dir = ensure_dir(config.output_dir / "reports")
    save_csv(metrics_df, report_dir / "metrics_summary.csv")

    display_cols = [
        "route",
        "stage",
        "source",
        "hit_rate@5",
        "mrr@5",
        "hit_rate@10",
        "mrr@10",
        "candidate_rows",
        "candidate_users",
        "users_with_less_than_10",
    ]
    existing = [col for col in display_cols if col in metrics_df.columns]

    lines = [
        "# 无 testA 泄露三路线离线评估报告",
        "",
        f"- 运行档位：`{config.mode}`",
        "- 离线指标全部来自 `train_click_log.csv` 内部 last-click 验证。",
        "- `testA_click_log.csv` 未用于训练、调参、召回构建、排序训练或指标计算。",
        "- 指标：`HitRate@5/10`、`MRR@5/10`。",
        "",
        "## 总指标表",
        "",
        _dataframe_to_markdown(metrics_df[existing]),
        "",
        "## 结果解读",
        "",
        "- `baseline / final`：官方 ItemCF baseline 的离线复现结果。",
        "- `best / single_recall`：多路召回中每条召回源独立计算的命中表现。",
        "- `best / merged_dedup`：多路召回按 `(user_id, click_article_id)` 去重合并后的候选覆盖能力。",
        "- `best / final_rank`：树模型排序后的最终离线指标，是传统推荐路线的主结果。",
        "- `generative / final`：Semantic ID + Transformer 自回归生成式推荐的离线结果。",
        "",
        "## 简历可引用口径",
        "",
        "- 围绕新闻推荐点击预测任务，搭建无测试集泄露的离线评估体系，以训练集内部 last-click 作为验证标签，统一比较 ItemCF baseline、多路召回+树模型排序、生成式推荐三条路线。",
        "- 设计并实现多路召回链路，包含 time-aware ItemCF、内容向量近邻、全局/城市热度与冷启动召回；对单路召回、去重候选和最终排序结果分别计算 `HitRate@5/10` 与 `MRR@5/10`，支持定位召回覆盖与排序增益。",
        "- 构建排序特征体系，融合召回源得分与排名、用户历史行为、文章类别/时间/热度、类别匹配、时间差、文章 embedding 相似度和 ItemCF 最近点击相似度，并使用 LightGBM/树模型完成候选重排。",
        "- 探索生成式推荐框架，将文章 embedding 聚类为 Semantic ID，并在 Transformer 中引入位置编码、文章发布时间 bucket 与用户行为时间间隔编码，用自回归方式生成候选文章序列。",
        "",
        "## 防泄露说明",
        "",
        "本报告不使用 `testA_click_log.csv` 计算任何离线指标。验证标签来自 `train_click_log.csv` 中验证用户的最后一次点击，模型输入只包含该点击之前的历史行为。",
    ]
    save_text("\n".join(lines), report_dir / "offline_comparison_report.md")
