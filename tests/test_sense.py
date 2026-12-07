"""Testy kontrol smyslu (Assure Part I, T5–T8): bias, kalibrační regrese, směr, semafor."""

import numpy as np
import pandas as pd
import pytest

from sba_risk.model import golden_loans
from sba_risk.sense import (
    bias_by_group,
    calibration_deciles,
    calibration_regression,
    direction_check,
    light_lower,
    register_t5_t8,
)
from sba_risk.uncertainty import expit, logit


def test_bias_and_relative_bias_by_hand():
    # Skupina A: riziko 0,2, skutečně 1 ze 2 (0,5) → bias −0,3. Skupina B: 0,5 vs. 0,5 → 0.
    # Celkem: průměrné riziko 0,35, skutečnost 0,5 → bias −0,15. Relativně: A −0,15, B +0,15.
    pred = pd.DataFrame({"sector": ["A", "A", "B", "B"], "bank": ["x", "y", "x", "y"],
                         "default": [1, 0, 1, 0], "risk_champion": [0.2, 0.2, 0.5, 0.5]})
    out = bias_by_group(pred, "sector", n_boot=20).set_index("group")
    assert out.loc["A", "bias"] == pytest.approx(-0.3)
    assert out.loc["B", "bias"] == pytest.approx(0.0)
    assert out.loc["A", "relative_bias"] == pytest.approx(-0.15)
    assert out.loc["B", "relative_bias"] == pytest.approx(0.15)
    assert out["loans"].tolist() == [2, 2]


def calibrated_sample(slope: float, n: int = 40_000, seed: int = 0):
    """Riziko z modelu a výsledky 0/1 vylosované tak, že skutečná pravděpodobnost je
    expit(slope · logit(riziko)). slope = 1 → model je dokonale kalibrovaný."""
    rng = np.random.default_rng(seed)
    risk = rng.uniform(0.05, 0.8, n)
    y = (rng.uniform(size=n) < expit(slope * logit(risk))).astype(int)
    return y, risk


def test_calibration_regression_finds_a_zero_and_b_one_for_a_calibrated_model():
    y, risk = calibrated_sample(slope=1.0)
    fit = calibration_regression(y, risk)
    assert fit["a"] == pytest.approx(0, abs=0.05)
    assert fit["b"] == pytest.approx(1, abs=0.05)


def test_calibration_regression_finds_overconfident_model():
    # Skutečnost je „plošší“ než predikce → model rozdíly přehání → b ≈ 0,5.
    y, risk = calibrated_sample(slope=0.5)
    assert calibration_regression(y, risk)["b"] == pytest.approx(0.5, abs=0.05)


def test_calibration_deciles_split_each_year_into_ten_groups():
    rng = np.random.default_rng(1)
    pred = pd.DataFrame({"year": np.repeat([2007, 2008], 500), "default": rng.integers(0, 2, 1000),
                         "risk_champion": rng.uniform(size=1000)})
    out = calibration_deciles(pred)
    assert out.groupby("year")["decile"].max().tolist() == [10, 10]
    assert out["loans"].sum() == 1000
    assert out.groupby("year")["mean_risk"].apply(lambda s: s.is_monotonic_increasing).all()


class EmployeeModel:
    """Vymyšlený model: riziko závisí jen na počtu zaměstnanců (log_no_emp)."""

    def __init__(self, sign: float):
        self.sign = sign

    def predict_proba(self, X):
        p = expit(-1 + self.sign * 0.5 * X["log_no_emp"].to_numpy())
        return np.column_stack([1 - p, p])


def test_direction_check_detects_wrong_direction():
    test = golden_loans().assign(no_emp=[5, 5, 0, 60, 10], gr_appv=100_000, bank_state="CA")
    good = direction_check(EmployeeModel(sign=-1), {"shift": 0.0, "low": 0.0, "high": 0.0}, test)
    wrong = direction_check(EmployeeModel(sign=+1), {"shift": 0.0, "low": 0.0, "high": 0.0}, test)
    assert good["loans"] == 4  # úvěr s 0 zaměstnanci se změnou nepohne → vynechán
    assert good["share_up"] == 0 and good["share_down"] == 1
    assert wrong["share_up"] == 1


def test_light_lower_follows_the_plan_thresholds():
    assert light_lower(0.029, green=0.03, red=0.06) == "zelená"
    assert light_lower(0.03, green=0.03, red=0.06) == "oranžová"
    assert light_lower(0.06, green=0.03, red=0.06) == "oranžová"
    assert light_lower(0.061, green=0.03, red=0.06) == "červená"


def test_register_t5_t8_lights():
    years = pd.DataFrame({"group": [2007, 2008], "bias": [-0.02, 0.045],
                          "bias_low": [-0.03, 0.03], "bias_high": [-0.01, 0.06]})
    sectors = pd.DataFrame({"group": ["A", "B", "C"], "loans": [5000, 5000, 10],
                            "relative_bias": [0.08, -0.01, 0.5], "p_relative": [0.001, 0.9, 0.001]})
    calibration = {"a": {"value": 0.0, "ci95": [0, 0]}, "b": {"value": 0.75, "ci95": [0.7, 0.8]}}
    direction = {"loans": 100, "share_up": 0.12, "share_down": 0.5,
                 "mean_change": -0.01, "median_change": -0.01}
    register = register_t5_t8(years, sectors, calibration, direction)
    assert register["T5"]["light"] == "oranžová"  # nejhorší rok |0,045| je mezi 3 a 6 p. b.
    assert register["T6"]["light"] == "červená"  # A je významně o 8 p. b. horší; C je malé
    assert list(register["T6"]["flagged"]) == ["A"]
    assert register["T7"]["light"] == "oranžová"  # b = 0,75
    assert register["T8"]["light"] == "oranžová"  # 12 % úvěrů jde špatným směrem
