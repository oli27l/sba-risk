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
    backtest,
    bank_weights,
    completeness,
    load_candidates,
    register_t1_t2,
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
