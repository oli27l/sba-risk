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
    TEST_YEARS,
    completeness,
    load_candidates,
    sha256,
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
