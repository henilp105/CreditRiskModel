import numpy as np
import pandas as pd

from credit_quant.models.scorecard import WoEScorecard


def test_higher_score_is_safer_and_reason_codes_name_the_risky_attribute():
    rng = np.random.default_rng(2)
    # WoE is higher when the bin is safer, so the default coefficient should be negative.
    safe = rng.normal(0.6, 0.05, 400)
    risky = rng.normal(-0.8, 0.05, 400)
    woe = pd.DataFrame({"utilization_woe": np.concatenate([safe, risky]), "noise_woe": rng.normal(0, 0.05, 800)})
    y = np.concatenate([np.zeros(400), np.ones(400)]).astype(int)
    card = WoEScorecard().fit(woe, y)
    points = card.points(woe)
    assert points["score"].iloc[:400].mean() > points["score"].iloc[400:].mean()
    codes = card.reason_codes(woe.iloc[[400]], top_k=2)
    assert codes[0][0]["feature"] == "utilization"
    assert codes[0][0]["points"] < 0
