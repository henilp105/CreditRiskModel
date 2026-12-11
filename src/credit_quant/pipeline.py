"""Train the scorecard and constrained boosters on one leakage-safe split."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from credit_quant.config import ExperimentConfig, load_scenarios
from credit_quant.data.ingest import select_pd_frame
from credit_quant.data.splits import chronological_masks, maturity_mask, resolved_default_flag, seeded_masks
from credit_quant.features.binning import OptimalBinningModel
from credit_quant.models.calibration import adjust_prior_odds, fit_calibrators
from credit_quant.models.gbdt import (
    apply_caps,
    constraint_vector,
    predict_pd,
    prepare_gbdt_frame,
    shap_reason_codes,
    train_lightgbm,
    train_xgboost,
    tree_shap_values,
    winsorize_caps,
)
from credit_quant.models.scorecard import WoEScorecard
from credit_quant.risk.basel_irb import VASICEK_LIMITATIONS, regulatory_capital
from credit_quant.risk.ifrs9_ecl import scenario_weighted_ecl, staged_ecl
from credit_quant.validation.metrics import (
    calibration_report,
    characteristic_stability_index,
    discrimination_report,
    gini_stability,
    periodic_gini,
    population_stability_index,
    rank_order_table,
    vintage_central_tendency,
)


def prepare_cohort(config: ExperimentConfig, frame: pd.DataFrame) -> pd.DataFrame:
    """Apply maturity and resolved-outcome filters before any feature fit."""
    work = frame.copy()
    if config.status_column:
        if config.status_column not in work.columns:
            raise KeyError(config.status_column)
        work[config.target] = resolved_default_flag(work[config.status_column])
        if config.time_column and config.term_column and config.asof:
            seasoned = maturity_mask(work[config.time_column], work[config.term_column], config.asof)
            work = work.loc[seasoned].copy()
        work = work.loc[work[config.target].notna()].copy()
        work[config.target] = work[config.target].astype(int)
    auxiliaries = [config.time_column, config.term_column, config.status_column, "days_past_due"]
    projected = select_pd_frame(work, config.allowlist, config.quarantine, config.target, auxiliaries=auxiliaries)
    return projected.reset_index(drop=True)


def _split_masks(config: ExperimentConfig, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if config.split.method == "chronological":
        if config.time_column is None or config.time_column not in frame.columns:
            raise ValueError("chronological split requires the time column on the cohort frame")
        return chronological_masks(frame[config.time_column], config.split.train_end, config.split.oot_val_end)
    return seeded_masks(len(frame), config.split.train_fraction, config.split.oot_val_fraction, config.split.seed)


def _require_both_classes(y: np.ndarray, name: str) -> None:
    if len(np.unique(y)) < 2:
        raise ValueError(f"{name} split contains only one class")


def _scenario_pairs(config: ExperimentConfig) -> list[tuple[float, np.ndarray]]:
    path = Path(config.macro_scenarios)
    if not path.exists():
        path = Path("configs/macro_scenarios.yaml")
    book = load_scenarios(path)
    return [(item.weight, np.asarray(item.z, dtype=float)) for item in book.scenarios]


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def run_experiment(
    config: ExperimentConfig,
    frame: pd.DataFrame,
    compute_shap: bool = False,
) -> dict:
    cohort = prepare_cohort(config, frame)
    train, validation, holdout = _split_masks(config, cohort)
    y = cohort[config.target].to_numpy(dtype=int)
    _require_both_classes(y[train], "train")
    _require_both_classes(y[validation], "OOT validation")
    _require_both_classes(y[holdout], "OOT holdout")

    labelled = cohort[config.allowlist].copy()
    binner = OptimalBinningModel(
        min_share=config.binning_min_share,
        max_n_bins=config.binning_max_bins,
        method=config.binning_method,
    )
    binner.fit(
        labelled.loc[train],
        y[train],
        special_codes=config.special_codes,
        monotone=config.monotone_constraints,
        ordered_levels=config.ordered_levels,
    )
    woe = binner.transform(labelled)

    gbdt_source = prepare_gbdt_frame(cohort[config.allowlist], config.special_codes, config.mnar_columns)
    for column, levels in config.ordered_levels.items():
        if column in cohort.columns:
            gbdt_source[column] = cohort[column].map({level: float(i) for i, level in enumerate(levels)})
    caps = winsorize_caps(gbdt_source.loc[train])
    gbdt = apply_caps(gbdt_source, caps)
    monotone = constraint_vector(list(gbdt.columns), config.monotone_constraints)

    models: dict = {}
    reports: dict = {}
    if "scorecard" in config.models:
        card = WoEScorecard(config.pdo, config.base_score, config.base_odds)
        card.fit(woe.loc[train], y[train])
        models["scorecard"] = {
            "kind": "scorecard",
            "estimator": card,
            "train": card.predict_proba(woe.loc[train]),
            "val": card.predict_proba(woe.loc[validation]),
            "hold": card.predict_proba(woe.loc[holdout]),
            "matrix": woe,
        }
    tree_matrix = {"train": gbdt.loc[train], "val": gbdt.loc[validation], "hold": gbdt.loc[holdout]}
    if "lgbm_monotonic" in config.models:
        models["lgbm_monotonic"] = _boosted(
            "lgbm", tree_matrix, y, train, validation, holdout, monotone, config.split.seed
        )
    if "lgbm_unconstrained" in config.models:
        zeros = [0] * len(monotone)
        models["lgbm_unconstrained"] = _boosted(
            "lgbm", tree_matrix, y, train, validation, holdout, zeros, config.split.seed
        )
    if "xgb_monotonic" in config.models:
        models["xgb_monotonic"] = _boosted(
            "xgb", tree_matrix, y, train, validation, holdout, monotone, config.split.seed
        )

    scenarios = _scenario_pairs(config)
    economics = config.economics
    for name, bundle in models.items():
        val_scores = np.clip(bundle["val"], 1e-6, 1.0 - 1e-6)
        hold_scores = np.clip(bundle["hold"], 1e-6, 1.0 - 1e-6)
        calibrators = fit_calibrators(val_scores, y[validation])
        val_brier = {
            method: float(np.mean((cal.predict(val_scores) - y[validation]) ** 2))
            for method, cal in calibrators.items()
        }
        chosen = min(val_brier, key=val_brier.get)
        hold_sample = calibrators[chosen].predict(hold_scores)
        hold_population = adjust_prior_odds(hold_sample, config.negative_sampling_rate)
        disc = discrimination_report(y[holdout], hold_sample)
        dev = discrimination_report(y[train], bundle["train"])
        cal = calibration_report(y[holdout], hold_sample)
        psi = population_stability_index(bundle["train"], bundle["hold"])
        relative_drop = None
        if dev["gini"] not in (None,) and np.isfinite(dev["gini"]) and abs(dev["gini"]) > 1e-8:
            relative_drop = float((dev["gini"] - disc["gini"]) / abs(dev["gini"]))
        report = {
            "calibrator": chosen,
            "validation_brier_by_calibrator": val_brier,
            "discrimination": disc,
            "development_gini_in_sample": dev["gini"],
            "gini_relative_drop_vs_development": relative_drop,
            "gini_drop_alert": bool(relative_drop is not None and relative_drop > config.monitoring.gini_relative_drop),
            "calibration": cal,
            "psi": psi,
            "psi_alert": bool(psi > config.monitoring.psi_alert),
            "rank_order": rank_order_table(y[holdout], hold_sample).to_dict(orient="records"),
            "rank_order_breaks": int(rank_order_table(y[holdout], hold_sample)["reversal_vs_next"].sum()),
            "capital": _capital_summary(hold_population, economics),
            "ecl": _ecl_summary(hold_population, scenarios, economics, cohort.loc[holdout]),
        }
        if config.time_column and config.time_column in cohort.columns and config.split.method == "chronological":
            oot_scores = np.concatenate([bundle["val"], bundle["hold"]])
            period = np.concatenate(
                [
                    cohort.loc[validation, config.time_column].to_numpy(),
                    cohort.loc[holdout, config.time_column].to_numpy(),
                ]
            )
            y_oot = np.concatenate([y[validation], y[holdout]])
            series = periodic_gini(y_oot, oot_scores, period)
            report["periodic_gini"] = series
            report["gini_stability"] = gini_stability([row["gini"] for row in series])
            report["vintage_central_tendency"] = vintage_central_tendency(y[holdout], hold_sample, cohort.loc[holdout, config.time_column].to_numpy()).to_dict(orient="records")
        if name == "scorecard":
            risky = np.argsort(-hold_sample)[:8]
            coded = bundle["estimator"].reason_codes(bundle["matrix"].loc[holdout].iloc[risky], top_k=4)
            report["adverse_action_reason_codes"] = coded
        if compute_shap and bundle["kind"] == "tree":
            sample = bundle["matrix_hold"].head(60)
            values = tree_shap_values(bundle["estimator"], sample)
            report["treeshap_reason_codes"] = shap_reason_codes(values, list(sample.columns), top_k=4)
        reports[name] = report

    csi = characteristic_stability_index(gbdt.loc[train], gbdt.loc[holdout])
    binning_rows = []
    for feature, table in binner.tables.items():
        regular = [row for row in table.rows if row["kind"] == "regular"]
        binning_rows.append(
            {
                "feature": feature,
                "iv": table.iv,
                "monotonic": table.monotonic,
                "method": table.method,
                "trend": table.trend,
                "splits": table.splits,
                "n_regular_bins": len(regular),
                "zero_class_regular_bins": int(sum(row["events"] == 0 or row["non_events"] == 0 for row in regular)),
                "min_regular_share": float(min((row["count"] / int(train.sum()) for row in regular), default=1.0)),
            }
        )
    payload = {
        "experiment": config.name,
        "dataset": config.dataset,
        "n_train": int(train.sum()),
        "n_validation": int(validation.sum()),
        "n_holdout": int(holdout.sum()),
        "negative_sampling_rate": config.negative_sampling_rate,
        "binning": binning_rows,
        "csi": csi,
        "csi_alerts": [name for name, value in csi.items() if value > config.monitoring.csi_alert],
        "models": reports,
        "vasicek_limitations": list(VASICEK_LIMITATIONS),
        "split": {
            "method": config.split.method,
            "train_end": config.split.train_end,
            "oot_val_end": config.split.oot_val_end,
        },
    }
    return _jsonable(payload)


def _boosted(kind, matrices, y, train, validation, holdout, monotone, seed):
    trainer = train_lightgbm if kind == "lgbm" else train_xgboost
    estimator = trainer(
        matrices["train"],
        y[train],
        matrices["val"],
        y[validation],
        monotone,
        seed=seed,
    )
    return {
        "kind": "tree",
        "estimator": estimator,
        "train": predict_pd(estimator, matrices["train"]),
        "val": predict_pd(estimator, matrices["val"]),
        "hold": predict_pd(estimator, matrices["hold"]),
        "matrix_hold": matrices["hold"],
    }


def _capital_summary(pd_population: np.ndarray, economics) -> dict:
    capital = regulatory_capital(
        pd_population,
        economics.lgd,
        economics.ead,
        exposure=economics.exposure,
        maturity=economics.maturity,
    )
    return {
        "exposure": economics.exposure,
        "mean_pd": float(np.mean(capital["pd"])),
        "mean_k": float(np.mean(capital["k"])),
        "sum_rwa": float(np.sum(capital["rwa"])),
        "mean_rho": float(np.mean(capital["rho"])),
        "legacy_106_applied": False,
    }


def _ecl_summary(pd_population, scenarios, economics, holdout_frame: pd.DataFrame) -> dict:
    twelve = scenario_weighted_ecl(
        pd_population,
        scenarios,
        economics.lgd,
        economics.ead,
        economics.eir,
        exposure=economics.exposure,
        horizon=1,
    )
    lifetime = scenario_weighted_ecl(
        pd_population,
        scenarios,
        economics.lgd,
        economics.ead,
        economics.eir,
        exposure=economics.exposure,
    )
    if "days_past_due" in holdout_frame.columns:
        from credit_quant.risk.ifrs9_ecl import assign_stage

        stage = assign_stage(holdout_frame["days_past_due"].to_numpy(), pd_population, pd_population)
        provision = staged_ecl(
            pd_population,
            scenarios,
            stage,
            economics.lgd,
            economics.ead,
            economics.eir,
            exposure=economics.exposure,
        )
        stage_counts = {str(level): int(np.sum(stage == level)) for level in (1, 2, 3)}
    else:
        provision = twelve
        stage_counts = {"1": int(len(pd_population)), "2": 0, "3": 0}
    return {
        "twelve_month_ecl": float(np.sum(twelve)),
        "lifetime_ecl": float(np.sum(lifetime)),
        "staged_ecl": float(np.sum(provision)),
        "stage_counts": stage_counts,
        "note": "Scenario weights multiply ECL after the lifetime sum.",
    }
