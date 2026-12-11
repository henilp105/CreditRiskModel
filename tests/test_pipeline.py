from credit_quant.config import load_experiment
from credit_quant.data.synthetic import make_gmsc, make_lending_club_like
from credit_quant.pipeline import run_experiment


def test_gmsc_demo_emits_four_pillars_without_zero_event_bins():
    config = load_experiment("configs/ci_gmsc.yaml").model_copy(
        update={"binning_method": "merge", "models": ["scorecard", "lgbm_monotonic", "lgbm_unconstrained", "xgb_monotonic"]}
    )
    report = run_experiment(config, make_gmsc(n_rows=1200, seed=7))
    assert report["n_train"] + report["n_validation"] + report["n_holdout"] == 1200
    assert {row["zero_class_regular_bins"] for row in report["binning"]} == {0}
    assert all(row["monotonic"] for row in report["binning"])
    scorecard = report["models"]["scorecard"]
    assert scorecard["discrimination"]["gini"] > 0.2
    assert "brier" in scorecard["calibration"]
    assert scorecard["adverse_action_reason_codes"]
    assert report["models"]["lgbm_monotonic"]["capital"]["legacy_106_applied"] is False
    assert report["models"]["lgbm_monotonic"]["ecl"]["lifetime_ecl"] > report["models"]["lgbm_monotonic"]["ecl"]["twelve_month_ecl"]
    assert len(report["vasicek_limitations"]) == 4


def test_lending_club_demo_keeps_cashflows_out_and_splits_by_issue_month():
    config = load_experiment("configs/lending_club.yaml").model_copy(
        update={"binning_method": "merge", "models": ["scorecard", "lgbm_monotonic"]}
    )
    report = run_experiment(config, make_lending_club_like(n_rows=1200, seed=11))
    assert report["split"]["method"] == "chronological"
    assert report["n_holdout"] > 0
    scorecard = report["models"]["scorecard"]
    assert "gini_stability" in scorecard
    assert scorecard["discrimination"]["roc_auc"] > 0.5
