"""Pydantic schemas for experiment YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

Exposure = Literal["corporate", "residential_mortgage", "qrre", "other_retail"]


class SplitSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    method: Literal["chronological", "seeded"]
    train_end: str | None = None
    oot_val_end: str | None = None
    train_fraction: float = 0.6
    oot_val_fraction: float = 0.2
    seed: int = 42

    @model_validator(mode="after")
    def _bounds(self) -> SplitSpec:
        if self.method == "chronological":
            if self.train_end is None or self.oot_val_end is None:
                raise ValueError("chronological splits require train_end and oot_val_end")
        else:
            total = self.train_fraction + self.oot_val_fraction
            if not (0 < self.train_fraction < 1 and 0 < self.oot_val_fraction < 1 and total < 1):
                raise ValueError("seeded fractions must leave a non-empty holdout")
        return self


class EconomicsSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    exposure: Exposure = "other_retail"
    lgd: float = 0.45
    ead: float = 1.0
    eir: float = 0.12
    maturity: float = 2.5


class MonitoringSpec(BaseModel):
    """Policy thresholds. PSI bands follow the usual scorecard convention, not a statute."""

    model_config = ConfigDict(extra="forbid")

    psi_alert: float = 0.25
    csi_alert: float = 0.25
    gini_relative_drop: float = 0.10


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    dataset: str
    target: str
    time_column: str | None = None
    term_column: str | None = None
    status_column: str | None = None
    asof: str | None = None
    split: SplitSpec
    allowlist: list[str]
    quarantine: list[str] = Field(default_factory=list)
    special_codes: dict[str, list[float]] = Field(default_factory=dict)
    mnar_columns: list[str] = Field(default_factory=list)
    monotone_constraints: dict[str, int] = Field(default_factory=dict)
    ordered_levels: dict[str, list[str]] = Field(default_factory=dict)
    negative_sampling_rate: float = 1.0
    binning_min_share: float = 0.05
    binning_max_bins: int = 6
    binning_method: Literal["optbinning", "merge"] = "optbinning"
    pdo: float = 20.0
    base_score: float = 600.0
    base_odds: float = 50.0
    economics: EconomicsSpec = Field(default_factory=EconomicsSpec)
    monitoring: MonitoringSpec = Field(default_factory=MonitoringSpec)
    models: list[str] = Field(
        default_factory=lambda: [
            "scorecard",
            "lgbm_monotonic",
            "lgbm_unconstrained",
            "xgb_monotonic",
        ]
    )
    macro_scenarios: str = "configs/macro_scenarios.yaml"

    @model_validator(mode="after")
    def _governance(self) -> ExperimentConfig:
        leaked = sorted(set(self.allowlist) & set(self.quarantine))
        if leaked:
            raise ValueError(f"allowlist contains quarantined post-origination fields: {leaked}")
        if self.target in self.allowlist:
            raise ValueError("target must not sit in the feature allowlist")
        rate = self.negative_sampling_rate
        if not 0 < rate <= 1:
            raise ValueError("negative_sampling_rate r must satisfy 0 < r <= 1")
        for name, direction in self.monotone_constraints.items():
            if direction not in (-1, 0, 1):
                raise ValueError(f"monotone constraint for {name} must be -1, 0, or 1")
        if not 0 < self.binning_min_share < 0.5:
            raise ValueError("binning_min_share must sit in (0, 0.5)")
        return self


class MacroScenario(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    weight: float
    z: list[float]


class MacroScenarioBook(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scenarios: list[MacroScenario]

    @model_validator(mode="after")
    def _weights(self) -> MacroScenarioBook:
        total = sum(s.weight for s in self.scenarios)
        if abs(total - 1.0) > 1e-8:
            raise ValueError(f"scenario weights must sum to 1, got {total}")
        if any(len(s.z) != len(self.scenarios[0].z) for s in self.scenarios):
            raise ValueError("every scenario Z path must share the same horizon")
        return self


def load_experiment(path: str | Path) -> ExperimentConfig:
    raw = yaml.safe_load(Path(path).read_text())
    return ExperimentConfig.model_validate(raw)


def load_scenarios(path: str | Path) -> MacroScenarioBook:
    raw = yaml.safe_load(Path(path).read_text())
    return MacroScenarioBook.model_validate(raw)
