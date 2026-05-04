from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ModeConfig:
    """控制不同运行档位的样本规模。"""

    name: str
    max_users: int
    valid_user_count: int
    rank_valid_ratio: float
    generative_epochs: int
    deep_epochs: int


MODE_CONFIGS = {
    "debug": ModeConfig("debug", max_users=2500, valid_user_count=500, rank_valid_ratio=0.25, generative_epochs=1, deep_epochs=1),
    "quick": ModeConfig("quick", max_users=30000, valid_user_count=5000, rank_valid_ratio=0.2, generative_epochs=2, deep_epochs=2),
    "full": ModeConfig("full", max_users=0, valid_user_count=30000, rank_valid_ratio=0.2, generative_epochs=4, deep_epochs=4),
}


@dataclass(frozen=True)
class ItemCFConfig:
    sim_topk: int = 120
    recall_num: int = 80
    hot_backfill_num: int = 200
    time_decay_days: float = 9.0
    history_len: int = 10


@dataclass(frozen=True)
class BestConfig:
    itemcf_recall_num: int = 60
    deep_recall_num: int = 60
    global_hot_recall_num: int = 30
    city_hot_recall_num: int = 30
    cold_recall_num: int = 20
    rank_recent_hist_len: int = 10
    feature_chunk_size: int = 50000


@dataclass(frozen=True)
class DeepConfig:
    hist_len: int = 12
    batch_size: int = 1024
    output_dim: int = 128
    hidden_dim: int = 256
    learning_rate: float = 8e-4
    weight_decay: float = 1e-5
    max_samples_per_user: int = 8
    recall_batch_size: int = 128


@dataclass(frozen=True)
class GenerativeConfig:
    # 参考 GRID/TIGER：前三层使用 Residual KMeans 学语义层级，最后一层动态追加 de-dup id。
    semantic_codebook_sizes: tuple[int, ...] = (32, 32, 32, 32)
    max_seq_items: int = 12
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    batch_size: int = 512
    learning_rate: float = 8e-4
    beam_size: int = 50
    candidates_per_code: int = 1

    @property
    def codebooks(self) -> int:
        return len(self.semantic_codebook_sizes) + 1


@dataclass(frozen=True)
class AnalysisConfig:
    root_dir: Path
    mode: str
    routes: tuple[str, ...]
    random_state: int = 2024
    use_gpu: bool = True
    itemcf: ItemCFConfig = field(default_factory=ItemCFConfig)
    best: BestConfig = field(default_factory=BestConfig)
    deep: DeepConfig = field(default_factory=DeepConfig)
    generative: GenerativeConfig = field(default_factory=GenerativeConfig)

    @property
    def analysis_dir(self) -> Path:
        return self.root_dir / "analysis"

    @property
    def output_dir(self) -> Path:
        return self.analysis_dir / "outputs"

    @property
    def split_dir(self) -> Path:
        return self.output_dir / "splits"

    @property
    def mode_config(self) -> ModeConfig:
        return MODE_CONFIGS[self.mode]


def build_config(root_dir: Path, mode: str, routes: list[str], use_gpu: bool = True) -> AnalysisConfig:
    if mode not in MODE_CONFIGS:
        raise ValueError(f"Unsupported mode: {mode}. Choose from {sorted(MODE_CONFIGS)}")
    normalized_routes = tuple(route.strip() for route in routes if route.strip())
    allowed = {"baseline", "best", "generative", "grid"}
    unknown = set(normalized_routes) - allowed
    if unknown:
        raise ValueError(f"Unsupported routes: {sorted(unknown)}")
    return AnalysisConfig(root_dir=root_dir, mode=mode, routes=normalized_routes, use_gpu=use_gpu)
