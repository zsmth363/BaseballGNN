"""Run configuration: loaded from a TOML file, optionally overridden from the command line."""
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

from baseball_gnn.paths import CONFIG_DIR

DEFAULT_CONFIG = CONFIG_DIR / "default.toml"


@dataclass
class DataConfig:
    train_seasons: list[str] = field(default_factory=lambda: [str(y) for y in range(2015, 2022)])
    val_season: str = "2022"
    test_season: str = "2023"


@dataclass
class FeatureConfig:
    include_current_obp: bool = False   # keep this season's OBP as a batter feature
    per_pa_rates: bool = False          # convert batter counting stats to per-PA rates


@dataclass
class ModelConfig:
    embed_dim: int = 16
    hidden: int = 64


@dataclass
class TrainingConfig:
    epochs: int = 149
    lr: float = 1e-4
    device: str = "auto"


@dataclass
class EvaluationConfig:
    top_n_features: int = 20


@dataclass
class RunConfig:
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        """Build from a nested dict (TOML or a saved checkpoint). Unknown keys raise TypeError."""
        d = dict(d)
        return cls(
            seed=d.pop("seed", 42),
            data=DataConfig(**d.pop("data", {})),
            features=FeatureConfig(**d.pop("features", {})),
            model=ModelConfig(**d.pop("model", {})),
            training=TrainingConfig(**d.pop("training", {})),
            evaluation=EvaluationConfig(**d.pop("evaluation", {})),
            **d,
        )


def load_config(path=None):
    """Load a RunConfig from a TOML file (default: configs/default.toml)."""
    path = Path(path) if path is not None else DEFAULT_CONFIG
    with open(path, "rb") as f:
        cfg = RunConfig.from_dict(tomllib.load(f))
    # Seasons are matched against filenames as strings
    cfg.data.train_seasons = [str(s) for s in cfg.data.train_seasons]
    cfg.data.val_season = str(cfg.data.val_season)
    cfg.data.test_season = str(cfg.data.test_season)
    return cfg


def to_toml(cfg):
    """Serialize a RunConfig to TOML text (for saving alongside a run)."""
    def fmt(v):
        if isinstance(v, str):
            return f'"{v}"'
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, list):
            return "[" + ", ".join(fmt(x) for x in v) + "]"
        return repr(v)

    d = cfg.to_dict()
    lines = [f"seed = {fmt(d.pop('seed'))}", ""]
    for section, values in d.items():
        lines.append(f"[{section}]")
        lines += [f"{k} = {fmt(v)}" for k, v in values.items()]
        lines.append("")
    return "\n".join(lines)
