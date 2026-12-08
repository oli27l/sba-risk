"""Testy stresu (Assure Part III, S1–S3): PSI, očekávaný zisk, bod zlomu, scénář, semafory."""

import numpy as np
import pandas as pd
import pytest

from sba_risk.stress import (amount_bins, amount_curve, break_points, expected_profit, find_zero,
                             input_table, matching_shift, psi, register_s1_s3, rule_approvals,
                             scenario, stress)
from sba_risk.uncertainty import expit


def test_psi_is_zero_for_the_same_data_and_large_for_a_big_shift():
    rng = np.random.default_rng(0)
    old = pd.Series(rng.normal(size=5000))
    assert psi(old, old) == pytest.approx(0)
    assert psi(old, pd.Series(rng.normal(size=5000))) < 0.05  # jen náhoda
    assert psi(old, pd.Series(rng.normal(1.0, 1, size=5000))) > 0.25  # posun o 1 sd


def test_psi_handles_categories_and_a_new_category():
    old = pd.Series(["A"] * 50 + ["B"] * 50)
    same = pd.Series(["B"] * 50 + ["A"] * 50)
    new = pd.Series(["A"] * 50 + ["C"] * 50)  # „C“ v datech učení nebylo
    assert psi(old, same) == pytest.approx(0)
    assert psi(old, new) > 1


def test_input_table_reports_range_share_and_new_categories():
    past = pd.DataFrame({"log_gr_appv": np.log([10_000, 50_000, 100_000, 200_000]),
                         "gr_appv": [10_000, 50_000, 100_000, 200_000],
                         "low_doc": [1.0, 0, 0, 1], "sector": ["A", "A", "B", "B"]})
    test = pd.DataFrame({"log_gr_appv": np.log([1_000, 50_000, 300_000, 400_000]),
                         "gr_appv": [1_000, 50_000, 300_000, 400_000],
                         "low_doc": [0.0, 0, 0, 0], "sector": ["A", "C", "B", "B"]})
    ranges = {"numeric": {"gr_appv": [5_000, 250_000]}}
    out = input_table(past, test, ranges, ["log_gr_appv", "low_doc", "sector"]).set_index("input")
    assert out.loc["log_gr_appv", "test_below"] == 0.25
    assert out.loc["log_gr_appv", "test_above"] == 0.5
    assert out.loc["low_doc", "train_share_1"] == 0.5 and out.loc["low_doc", "test_share_1"] == 0
    assert out.loc["sector", "new_categories"] == "C"


def test_expected_profit_by_hand():
    # Úvěr 100 000 USD, riziko 0,2, marže 0,1, LGD 0,5, záruka 0,5:
    # 0,8 · 0,1 · 100 000 − 0,2 · 0,5 · 0,5 · 100 000 = 8 000 − 5 000 = 3 000.
    # Druhý úvěr je zamítnutý (0) → průměr na žádost 1 500.
    out = expected_profit([0.2, 0.9], [100_000, 100_000], [0.5, 0.5], [True, False], 0.0, 0.5, 0.1)
    assert out == pytest.approx(1_500)
    # Posun δ = logit zvýší riziko → zisk klesne.
    assert expected_profit([0.2], [100_000], [0.5], [True], 0.5, 0.5, 0.1) < 3_000


def test_find_zero():
    assert find_zero(lambda x: 1 - x) == pytest.approx(1, abs=1e-5)
    assert find_zero(lambda x: -1 - x) == pytest.approx(-1, abs=1e-5)
    assert find_zero(lambda x: 10.0) == np.inf
    assert find_zero(lambda x: -10.0) == -np.inf


def test_matching_shift_reaches_the_target_mean():
    risk = np.array([0.1, 0.2, 0.3, 0.4])
    delta = matching_shift(risk, 0.45)
    assert delta > 0
    assert expit(np.log(risk / (1 - risk)) + delta).mean() == pytest.approx(0.45, abs=1e-5)


def fake_pred(n: int = 1000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"risk_champion": rng.uniform(0.02, 0.6, n),
                         "gr_appv": rng.uniform(10_000, 500_000, n), "sba_share": 0.75})


def test_break_point_makes_profit_zero_and_careful_rule_lasts_longer():
    pred = fake_pred()
    high = expit(np.log(pred["risk_champion"] / (1 - pred["risk_champion"])) + 0.7)
    approvals = rule_approvals(pred, high, lgd=0.6)
    points = break_points(pred, approvals, lgd=0.6)
    for rule, ok in approvals.items():
        delta = points[rule]["delta_star"]
        profit = expected_profit(pred["risk_champion"], pred["gr_appv"], pred["sba_share"], ok,
                                 delta, 0.6)
        assert profit == pytest.approx(0, abs=1e-2)
        k = points[rule]["lgd_multiplier_star"]
        assert expected_profit(pred["risk_champion"], pred["gr_appv"], pred["sba_share"], ok,
                               0.0, 0.6 * k) == pytest.approx(0, abs=1e-6)
    assert points["opatrné pravidlo"]["delta_star"] > points["běžné pravidlo"]["delta_star"]
    assert points["běžné pravidlo"]["delta_star"] > points["schválit vše"]["delta_star"]


def test_stress_curve_and_scenario():
    pred = fake_pred()
    approvals = rule_approvals(pred, pred["risk_champion"] + 0.1, lgd=0.6)
    curve = stress(pred, approvals, 0.6, [0.0, 0.5, 1.0])
    assert curve["mean_risk"].is_monotonic_increasing
    assert curve["schválit vše"].is_monotonic_decreasing
    out = scenario(pred, approvals, 0.5, 0.6)
    assert out["schválit vše"]["approved"] == 1
    assert out["běžné pravidlo"]["profit_per_loan"] == pytest.approx(
        curve.loc[1, "běžné pravidlo"])


class AmountModel:
    """Vymyšlený model: riziko klesá s částkou, ale nad 1 mil. USD je ploché (jako stromy)."""

    def predict_proba(self, X):
        p = expit(-1 - 0.3 * np.minimum(X["log_gr_appv"].to_numpy(), np.log(1e6)) + 3)
        return np.column_stack([1 - p, p])


def test_amount_curve_goes_flat_outside_the_data():
    from sba_risk.features import FEATURES
    loans = pd.DataFrame({c: [0.0, 1.0] for c in FEATURES})
    curve = amount_curve(AmountModel(), {"shift": 0.0, "low": 0.0, "high": 0.0}, loans,
                         [10_000, 100_000, 1e6, 5e6])
    assert curve["risk"].iloc[0] > curve["risk"].iloc[1] > curve["risk"].iloc[2]
    assert curve["risk"].iloc[3] == pytest.approx(curve["risk"].iloc[2])


def test_amount_bins_last_group_is_above_the_training_range():
    pred = pd.DataFrame({"gr_appv": [20_000, 100_000, 300_000, 800_000, 2_000_000, 3_000_000],
                         "risk_champion": 0.2, "default": [1, 0, 0, 0, 1, 0]})
    out = amount_bins(pred, high=1_407_000)
    assert out["loans"].tolist() == [1, 1, 1, 1, 2]
    assert out["actual"].iloc[-1] == 0.5


def test_register_s1_s3_lights():
    inputs = pd.DataFrame({"input": ["a", "b", "c", "d"], "psi": [0.3, 0.5, 0.05, 1.0]})
    points = {"běžné pravidlo": {"delta_star": 1.2}}
    crisis = {"běžné pravidlo": {"profit_per_loan": -100.0},
              "schválit vše": {"profit_per_loan": -500.0}}
    register = register_s1_s3(inputs, points, delta_2007=1.0, crisis=crisis)
    assert register["S1"]["light"] == "červená" and register["S1"]["value"] == 3
    assert register["S2"]["light"] == "oranžová"  # 1,2 je mezi 1,0 a 1,5
    assert register["S3"]["light"] == "oranžová"  # ztráta, ale menší než schválit vše
    calm = register_s1_s3(inputs.iloc[2:3], {"běžné pravidlo": {"delta_star": 2.0}}, 1.0,
                          {"běžné pravidlo": {"profit_per_loan": 50.0},
                           "schválit vše": {"profit_per_loan": 10.0}})
    assert [calm[t]["light"] for t in ("S1", "S2", "S3")] == ["zelená"] * 3
