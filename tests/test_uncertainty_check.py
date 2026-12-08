"""Testy kontroly nejistoty (Assure Part II, U1–U4): interval, pokrytí, DeLong, šedá zóna."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from sba_risk.uncertainty import expit, logit
from sba_risk.uncertainty_check import (auc_drop_test, bootstrap_draws, bounds, careful_rule,
                                        coverage_by_year, coverage_cells, delong, grey_zone,
                                        model_disagreement, normal_cdf, register_u1_u4)
from test_backtest import fake_predictions

# Interval jako v balíčku: posun 0,5 a hranice 0,5 pod a 0,5 nad posunutou predikcí (v logitu).
SHIFTS = {"80": {"shift": 0.5, "low": 0.0, "high": 1.0},
          "90": {"shift": 0.5, "low": -0.5, "high": 1.5}}


def test_bounds_lie_around_the_shifted_risk():
    risk = np.array([0.1, 0.3, 0.6])
    low, high = bounds(risk, SHIFTS["80"])
    assert logit(low) == pytest.approx(logit(risk) - 0.5)
    assert logit(high) == pytest.approx(logit(risk) + 0.5)
    wide_low, wide_high = bounds(risk, SHIFTS["90"])
    assert (wide_low < low).all() and (wide_high > high).all()


def test_normal_cdf():
    assert normal_cdf(0) == pytest.approx(0.5)
    assert normal_cdf(1.96) == pytest.approx(0.975, abs=1e-3)


def test_delong_auc_equals_sklearn_also_with_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    a = np.round(y * 0.3 + rng.uniform(size=500), 1)  # zaokrouhlení → hodně shodných hodnot
    b = rng.uniform(size=500)
    auc, cov = delong(y, a, b)
    assert auc[0] == pytest.approx(roc_auc_score(y, a))
    assert auc[1] == pytest.approx(roc_auc_score(y, b))
    assert cov.shape == (2, 2)


def test_delong_variance_matches_bootstrap_of_independent_rows():
    rng = np.random.default_rng(1)
    n = 2000
    y = rng.integers(0, 2, n)
    s = y * 0.5 + rng.normal(size=n)
    _, cov = delong(y, s)
    boot = []
    for _ in range(400):
        rows = rng.integers(0, n, n)
        boot.append(roc_auc_score(y[rows], s[rows]))
    assert np.sqrt(cov[0, 0]) == pytest.approx(np.std(boot), rel=0.15)


def test_delong_difference_of_a_model_with_itself_has_zero_variance():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 300)
    s = rng.uniform(size=300)
    _, cov = delong(y, s, s)
    assert cov[0, 0] + cov[1, 1] - 2 * cov[0, 1] == pytest.approx(0, abs=1e-12)


def test_auc_drop_test():
    assert auc_drop_test(0.68, 0.68, 0.01)["p_value"] == pytest.approx(0.5)
    result = auc_drop_test(0.68, 0.68 - 1.645 * 0.01, 0.01)
    assert result["drop"] == pytest.approx(0.01645)
    assert result["p_value"] == pytest.approx(0.05, abs=1e-3)


def test_coverage_cells_and_years():
    rng = np.random.default_rng(3)
    n = 20_000
    risk = rng.uniform(0.05, 0.6, n)
    pred = pd.DataFrame({"year": rng.choice([2007, 2008], n), "risk_champion": risk,
                         "default": (rng.uniform(size=n) < risk).astype(int)})
    cells = coverage_cells(pred, SHIFTS)
    assert len(cells) == 20 and cells["loans"].sum() == n
    assert cells["covered_90"].all()  # model je přesný a interval široký → vše pokryto
    assert (cells["low_90"] < cells["low_80"]).all()

    years = coverage_by_year(pred, SHIFTS, {2007: 0.5, 2008: 1.0})
    assert years["loans"].sum() == n
    row = years.set_index("year")
    assert row.loc[2007, "actual_if_missing_repaid"] == pytest.approx(row.loc[2007, "actual"] / 2)
    assert row.loc[2008, "actual_if_missing_repaid"] == pytest.approx(row.loc[2008, "actual"])


def test_grey_zone_by_hand():
    # Marže 0,1, LGD 0,5, záruka 50 % → práh 0,1 / (0,1 + 0,25) = 0,286.
    pred = pd.DataFrame({"sba_share": 0.5, "risk_champion": [0.05, 0.28, 0.80]})
    out = grey_zone(pred, SHIFTS["90"], lgd=0.5, margin=0.1)
    assert out == pytest.approx({"sure_approve": 1 / 3, "sure_reject": 1 / 3, "grey": 1 / 3})


def test_model_disagreement_by_hand():
    # Práh 0,286 (jako výše). Úvěr 1: oba schválí. Úvěr 2: jen champion. Úvěr 3: jen challenger.
    pred = pd.DataFrame({"sba_share": 0.5, "default": [0, 0, 1],
                         "risk_champion": [0.1, 0.2, 0.5], "risk_challenger": [0.1, 0.4, 0.2]})
    out = model_disagreement(pred, lgd=0.5, margin=0.1)
    assert out["share_differ"] == pytest.approx(2 / 3)
    assert out["groups"]["jen champion schválí"] == {"share": pytest.approx(1 / 3), "default_rate": 0}
    assert out["groups"]["jen challenger schválí"]["default_rate"] == 1
    assert out["mean_abs_risk_diff"] == pytest.approx((0 + 0.2 + 0.3) / 3)


def test_careful_rule_approves_fewer_loans_and_counts_profit():
    pred = fake_predictions()
    _, high = bounds(pred["risk_champion"], SHIFTS["80"])
    draws = bootstrap_draws(pred, high, lgd=0.5, margin=0.1, n_boot=50)
    out = careful_rule(pred, high, draws, lgd=0.5, margin=0.1)
    assert out["approved_careful"] <= out["approved_normal"]
    assert draws["auc_champion"].between(0.9, 1).all()  # champion v datech skoro zná výsledek
    assert out["ci95"][0] <= out["diff_per_loan_usd"] <= out["ci95"][1]


def test_register_u1_u4_lights():
    cells = pd.DataFrame({"covered_80": [True] * 10 + [False] * 10,
                          "covered_90": [True] * 13 + [False] * 7})
    auc = {"ecb_test_bank_bootstrap": auc_drop_test(0.68, 0.60, 0.02)}
    register = register_u1_u4(cells, auc, {"grey": 0.45, "sure_approve": 0.3, "sure_reject": 0.25},
                              {"share_differ": 0.08})
    assert register["U1"]["light"] == "oranžová"  # 65 % buněk
    assert register["U1"]["coverage_80"] == 0.5
    assert register["U2"]["light"] == "červená"  # pokles 0,08 a p < 0,05
    assert register["U3"]["light"] == "červená"  # 45 % v šedé zóně
    assert register["U4"]["light"] == "zelená"
    small_drop = {"ecb_test_bank_bootstrap": auc_drop_test(0.68, 0.66, 0.005)}
    assert register_u1_u4(cells, small_drop, {"grey": 0.1}, {"share_differ": 0.1})["U2"]["light"] \
        == "oranžová"
