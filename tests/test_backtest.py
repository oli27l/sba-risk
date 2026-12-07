"""Testy backtestu (Assure Part I): otisk souboru, úplnost dat, zmrazení kandidátů."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from sba_risk.backtest import (
    CANDIDATES_PATH,
    CHALLENGERS,
    FIT_YEARS,
    ROLES,
    TEST_YEARS,
    approvals,
    backtest,
    bank_weights,
    centered_p_value,
    completeness,
    decision_comparison,
    holm,
    load_candidates,
    register_t1_t2,
    register_t3_t4,
    scores,
    segments,
    sha256,
    traffic_light,
)
from sba_risk.features import SPLITS
from sba_risk.model import MODEL_PATH, SectorRate, golden_loans
from sba_risk.uncertainty import fit_weighted


def test_sha256_of_known_content(tmp_path):
    path = tmp_path / "abc.txt"
    path.write_bytes(b"abc")
    assert sha256(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_test_years_come_after_all_years_used_in_develop():
    # Poctivý test: žádný rok, na který jsme se při vývoji dívali (ani 2004–06).
    assert FIT_YEARS == (1990, 2003)
    assert TEST_YEARS[0] > SPLITS["test"][1]


def test_challenger_settings_are_the_ones_chosen_in_develop():
    metrics = pd.read_csv("reports/model_metrics.csv").set_index("model")
    for name, params in CHALLENGERS.values():
        assert json.loads(metrics.loc[name, "params"]) == params


def test_completeness_compares_counts_with_official_numbers():
    df = pd.DataFrame({"approval_fy": ["2007"] * 3 + ["2008"]})
    out = completeness(df, official={2007: 6, 2008: 4, 2009: 10}).set_index("fiscal_year")
    assert out["in_data"].tolist() == [3, 1, 0]
    assert out["share"].tolist() == [0.5, 0.25, 0.0]


def test_fit_weighted_simple_model_equals_duplicated_rows():
    # Benchmark nemá pipeline: váha 2 = úvěr je v datech dvakrát, váha 0 = vůbec.
    X = pd.DataFrame({"sector": ["A", "A", "B", "B"]})
    y = pd.Series([1, 0, 1, 0])
    weighted = fit_weighted(SectorRate, X, y, np.array([2, 1, 0, 1]))
    duplicated = SectorRate().fit(X.iloc[[0, 0, 1, 3]], y.iloc[[0, 0, 1, 3]])
    assert weighted.rates_.to_dict() == duplicated.rates_.to_dict() == {"A": 2 / 3, "B": 0.0}
    assert weighted.overall_ == duplicated.overall_ == 0.5


def test_load_candidates_refuses_a_changed_model(tmp_path):
    path = tmp_path / "baseline.joblib"
    joblib.dump(SectorRate().fit(golden_loans(), pd.Series([0, 1, 0, 1, 0])), path)
    candidates = tmp_path / "candidates.json"
    candidates.write_text(json.dumps({"candidates": {"benchmark": {
        "model": "baseline", "file": str(path), "sha256": sha256(path), "shift": {}}}}))
    assert load_candidates(candidates)["benchmark"]["name"] == "baseline"

    path.write_bytes(path.read_bytes() + b"x")  # někdo soubor po zmrazení změnil
    with pytest.raises(ValueError, match="změnil"):
        load_candidates(candidates)


@pytest.mark.skipif(not CANDIDATES_PATH.exists(), reason="kandidáti ještě nejsou zmrazení")
def test_frozen_candidates_match_their_hashes_and_the_released_champion():
    frozen = json.loads(CANDIDATES_PATH.read_text())["candidates"]
    assert set(frozen) == {"champion", "challenger", "benchmark"}
    assert frozen["champion"]["sha256"] == sha256(MODEL_PATH)
    loaded = load_candidates()
    p = {role: c["model"].predict_proba(golden_loans())[:, 1] for role, c in loaded.items()}
    assert all(((0 < v) & (v < 1)).all() for v in p.values())


def fake_predictions(n: int = 400, seed: int = 0) -> pd.DataFrame:
    """Vymyšlené predikce na testu: champion zná výsledek skoro přesně, challenger trochu,
    benchmark dává všem stejné riziko."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    return pd.DataFrame({
        "bank": rng.choice([f"banka {i}" for i in range(20)], n),
        "sector": rng.choice(["Maloobchod", "Výroba"], n),
        "gr_appv": rng.uniform(10_000, 500_000, n),
        "new_business": rng.integers(0, 2, n),
        "year": rng.choice(list(TEST_YEARS), n),
        "default": y,
        "risk_champion": np.clip(y * 0.8 + 0.1 + rng.normal(0, 0.05, n), 0.01, 0.99),
        "risk_challenger": np.clip(y * 0.3 + 0.35 + rng.normal(0, 0.2, n), 0.01, 0.99),
        "risk_benchmark": np.full(n, 0.5),
        "sba_share": np.full(n, 0.5),
        "chgoff_prin_gr": np.where(y == 1, 50_000.0, np.nan),
    })


def test_scores_with_weights_equal_duplicated_rows():
    y, p = np.array([0, 1, 0, 1]), np.array([0.2, 0.7, 0.4, 0.3])
    w = np.array([2, 1, 0, 3])
    rows = np.repeat(np.arange(4), w)
    for metric, value in scores(y, p, w).items():
        assert value == pytest.approx(scores(y[rows], p[rows])[metric])


def test_bank_weights_give_all_loans_of_one_bank_the_same_weight():
    banks = pd.Series(["A", "A", "B", "C", None, None])
    draws = list(bank_weights(banks, n_boot=50, seed=1))
    assert len(draws) == 50
    for w in draws:
        assert w[0] == w[1] and w[4] == w[5]  # chybějící banka = jedna společná „banka“
        assert w[[0, 2, 3, 4]].sum() == 4  # vylosovaly se 4 banky (s opakováním)
    again = list(bank_weights(banks, n_boot=50, seed=1))
    assert all((a == b).all() for a, b in zip(draws, again))  # stejný seed = stejné vzorky


def test_segments_cover_years_amounts_new_business_and_large_sectors():
    pred = fake_predictions()
    pred.loc[:4, "sector"] = "Těžba"  # malé odvětví
    masks = segments(pred, min_segment=100)
    assert masks["celkem"].all()
    assert {f"rok {y}" for y in TEST_YEARS} <= set(masks)
    assert sum(name.startswith("částka") for name in masks) == 4
    assert {"Maloobchod", "Výroba"} <= set(masks) and "Těžba" not in masks
    assert sum(masks[f"rok {y}"].sum() for y in TEST_YEARS) == len(pred)


def test_traffic_light_follows_the_plan_thresholds():
    assert traffic_light(0.10, green=0.10, red=0.03) == "zelená"
    assert traffic_light(0.05, green=0.10, red=0.03) == "oranžová"
    assert traffic_light(0.03, green=0.10, red=0.03) == "oranžová"
    assert traffic_light(0.0299, green=0.10, red=0.03) == "červená"


def test_backtest_ranks_a_good_model_above_a_constant_one():
    table = backtest(fake_predictions(), n_boot=50, min_segment=100)
    get = table.set_index(["segment", "role", "metric"])["value"]
    assert get["celkem", "champion", "auc"] > 0.95
    assert get["celkem", "benchmark", "auc"] == 0.5
    assert get["celkem", "benchmark", "brier_skill"] == 0
    assert get["celkem", "champion", "brier_skill"] > get["celkem", "challenger", "brier_skill"] > 0
    assert (table["low"] <= table["value"] + 1e-12).all() and (table["value"] <= table["high"] + 1e-12).all()
    assert set(table["role"]) == set(ROLES)


def test_register_reads_t1_and_t2_from_the_table():
    register = register_t1_t2(backtest(fake_predictions(), n_boot=20, min_segment=100))
    assert register["T1"]["light"] == "zelená"  # champion je mnohem lepší než konstanta
    assert register["T2"]["light"] == "zelená"
    assert set(register["T2"]["value"]) == {str(y) for y in TEST_YEARS}


def test_approvals_follow_break_even_threshold():
    # Marže 10 %, LGD 0,5, záruka 0,5 → práh = 0,1 / (0,1 + 0,25) ≈ 0,286.
    pred = pd.DataFrame({"sba_share": [0.5, 0.5], "risk_champion": [0.2, 0.3],
                         "risk_challenger": [0.3, 0.2], "risk_benchmark": [0.29, 0.28]})
    out = approvals(pred, margin=0.10, lgd=0.5)
    assert out["champion"].tolist() == [True, False]
    assert out["challenger"].tolist() == [False, True]
    assert out["benchmark"].tolist() == [False, True]
    assert out["schválit vše"].all()


def test_centered_p_value():
    assert centered_p_value(0.0, np.array([-1.0, 1.0])) == 1.0  # nulový rozdíl: p = 1
    # Všechny bootstrapové průměry blízko kladného odhadu → rozdíl je skutečný, p malé.
    assert centered_p_value(10.0, np.full(999, 10.0)) == pytest.approx(1 / 1000)


def test_holm_multiplies_smallest_p_by_number_of_tests():
    assert holm({"T3": 0.01, "T4": 0.04}) == pytest.approx({"T3": 0.02, "T4": 0.04})
    assert holm({"T3": 0.03, "T4": 0.02}) == pytest.approx({"T3": 0.04, "T4": 0.04})
    assert holm({"T3": 0.6, "T4": 0.9}) == pytest.approx({"T3": 1.0, "T4": 1.0})


def test_profit_difference_counts_only_loans_where_rules_disagree():
    # Úvěr 1 splacen (zisk 10 % z 100 000), úvěr 2 odepsán (ztráta 50 % z 40 000 = 20 000).
    pred = pd.DataFrame({
        "bank": ["A", "B"], "year": [2007, 2007], "default": [0, 1], "gr_appv": [100_000, 50_000],
        "sba_share": [0.5, 0.5], "chgoff_prin_gr": [np.nan, 40_000],
        "risk_champion": [0.1, 0.9], "risk_challenger": [0.1, 0.1], "risk_benchmark": [0.9, 0.9],
    })
    table = decision_comparison(pred, lgd=0.5, margins=(0.10,), n_boot=20)
    get = table[table["period"] == "celkem"].set_index(["model_a", "model_b"])
    # champion zamítne odepsaný úvěr, challenger ho schválí → champion ušetří 20 000
    assert get.loc[("champion", "challenger"), "diff_total_usd"] == 20_000
    assert get.loc[("champion", "schválit vše"), "diff_total_usd"] == 20_000
    # benchmark zamítne oba: ušetří 20 000, ale přijde o zisk 10 000
    assert get.loc[("benchmark", "schválit vše"), "diff_total_usd"] == 10_000
    assert get.loc[("champion", "challenger"), "approved_a"] == 0.5


def test_register_t3_t4_on_a_model_that_knows_the_outcome():
    table = decision_comparison(fake_predictions(), lgd=0.6, n_boot=200)
    register = register_t3_t4(table)
    assert register["T4"]["light"] == "zelená"  # zamítá odepsané → vydělá víc při každé marži
    assert register["T3"]["diff_per_loan_usd"] > 0
    assert register["T3"]["p_holm"] >= register["T3"]["p_value"]
