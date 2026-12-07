"""Backtest zmrazených kandidátů (Model Assurance, Part I).

Plán testů je v assure/TEST_PLAN.md a vznikl dřív než výsledky (commit bf9c937).
Poctivý test jsou úvěry schválené 2007–08: roky 2004–06 jsme použili při vývoji.

Krok 14 (tento soubor zatím):
1. completeness(): kolik úvěrů z let 2006–08 v datech je proti oficiálním počtům SBA
   (kontrola dat, žádný model se na test nedívá),
2. freeze(): challenger a benchmark naučené na stejných letech jako champion + jejich posun
   stejným postupem, uložené do assure/frozen/ i s otiskem SHA-256.
"""

import hashlib
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sba_risk.features import SPLITS, X_y
from sba_risk.model import INFO_PATH, MODEL_PATH, MODELS, SEED
from sba_risk.uncertainty import (UNCERTAINTY_PATH, bank_bootstrap_deviations, interval_shifts,
                                  time_offsets)

FROZEN = Path("assure/frozen")
CANDIDATES_PATH = FROZEN / "candidates.json"
COMPLETENESS_PATH = Path("reports/assure/completeness.csv")
FIT_YEARS = (SPLITS["train"][0], SPLITS["valid"][1])
TEST_YEARS = (2007, 2008)

# Nastavení vybraná na validaci v Develop (reports/model_metrics.csv).
CHALLENGERS = {"challenger": ("logit", {"C": 0.01}), "benchmark": ("baseline", {})}

# Oficiální počty schválených úvěrů 7(a) podle fiskálních let (říjen–září), tisk a zprávy SBA.
OFFICIAL_7A_LOANS = {2006: 97_290, 2007: 99_607, 2008: 69_434}


def sha256(path) -> str:
    """Otisk souboru. Změní-li se v souboru jediný bajt, otisk vyjde úplně jinak."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def completeness(df: pd.DataFrame, official: dict = OFFICIAL_7A_LOANS) -> pd.DataFrame:
    """Kolik úvěrů z oficiálního počtu je v datech. Data končí v roce 2014 a úvěry, které
    tehdy ještě běžely, v nich chybí – u pozdějších let je jich proto méně."""
    counts = df.groupby(pd.to_numeric(df["approval_fy"], errors="coerce")).size()
    rows = [{"fiscal_year": year, "in_data": int(counts.get(year, 0)), "official": n,
             "share": counts.get(year, 0) / n} for year, n in official.items()]
    return pd.DataFrame(rows)


def recalibration_shift(make_model, past: pd.DataFrame) -> dict:
    """Posun v logit škále stejným postupem jako u championa (uncertainty.main):
    bootstrap po bankách na vzorku 20 000 úvěrů + chyba o 1–3 roky dopředu, jen z let 1990–2003."""
    sample = past.sample(20_000, random_state=SEED)
    deviations = bank_bootstrap_deviations(make_model, past, X_y(sample)[0])
    offsets = time_offsets(make_model, past, first_cutoff=1992, last_year=FIT_YEARS[1])
    return interval_shifts(deviations, offsets["offset"].to_numpy())


def freeze(past: pd.DataFrame, frozen: Path = FROZEN) -> dict:
    """Naučí challengera a benchmark na letech 1990–2003, uloží je a zapíše jejich otisky
    a posuny. Champion se nepřeučuje – bere se uložený model z balíčku (v0.1.0)."""
    info = json.loads(INFO_PATH.read_text())
    candidates = {"champion": {
        "model": info["model"], "params": info["params"], "file": os.path.relpath(MODEL_PATH),
        "sha256": sha256(MODEL_PATH), "shift": json.loads(UNCERTAINTY_PATH.read_text()),
    }}
    frozen.mkdir(parents=True, exist_ok=True)
    for role, (name, params) in CHALLENGERS.items():
        make_model = lambda name=name, params=params: MODELS[name](**params)  # noqa: E731
        path = frozen / f"{name}.joblib"
        joblib.dump(make_model().fit(*X_y(past)), path)
        candidates[role] = {"model": name, "params": params, "file": str(path),
                            "sha256": sha256(path), "shift": recalibration_shift(make_model, past)}
    return {"fit_years": list(FIT_YEARS), "test_years": list(TEST_YEARS), "candidates": candidates}


def load_candidates(path: Path = CANDIDATES_PATH) -> dict:
    """Načte zmrazené kandidáty. Když se soubor modelu od zmrazení změnil (jiný otisk),
    skončí chybou – testovat smíme jen přesně to, co bylo zmrazené."""
    frozen = json.loads(Path(path).read_text())["candidates"]
    out = {}
    for role, c in frozen.items():
        if sha256(c["file"]) != c["sha256"]:
            raise ValueError(f"{role}: soubor {c['file']} se od zmrazení změnil")
        out[role] = {"model": joblib.load(c["file"]), "shift": c["shift"], "name": c["model"]}
    return out


def main() -> None:
    from sba_risk.data import CLEAN_PATH
    from sba_risk.features import add_features, split_by_year

    df = pd.read_parquet(CLEAN_PATH)
    table = completeness(df)
    print("Úvěry v datech proti oficiálnímu počtu SBA 7(a) (fiskální roky):")
    print(table.to_string(index=False, formatters={"share": "{:.0%}".format}))
    COMPLETENESS_PATH.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(COMPLETENESS_PATH, index=False)

    parts = split_by_year(add_features(df))
    past = pd.concat([parts["train"], parts["valid"]])
    result = freeze(past)

    # Kontrola, že „stejný postup“ je opravdu stejný: přepočítaný posun championa = uložený.
    info = json.loads(INFO_PATH.read_text())
    check = recalibration_shift(lambda: MODELS[info["model"]](**info["params"]), past)
    saved = result["candidates"]["champion"]["shift"]
    assert np.isclose(check["shift"], saved["shift"]), (check, saved)

    CANDIDATES_PATH.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    for role, c in result["candidates"].items():
        print(f"{role:10} {c['model']:9} posun {c['shift']['shift']:+.3f}  {c['sha256'][:12]}…")
    print(f"\nUloženo do {CANDIDATES_PATH}")


if __name__ == "__main__":
    main()
