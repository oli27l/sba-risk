"""Jak jistý si je champion? (Model Assurance, Part II – testy U1–U4 z assure/TEST_PLAN.md)

U1 pokrytí: leží skutečný podíl odepsaných v 90% intervalu? (buňky rok × decil predikce)
U2 test AUC podle ECB: zhoršilo se řazení úvěrů oproti Develop víc, než by udělala náhoda?
U3 šedá zóna: u kolika úvěrů interval obsahuje práh schválení, takže rozhodnutí je nejisté?
U4 shoda modelů: u kolika úvěrů rozhodne champion jinak než challenger?

Interval je pro pravděpodobnost odepsání skupiny podobných úvěrů v roce schválení, ne pro
výsledek jednoho úvěru (ten je jen 0, nebo 1). Predikce se berou z backtest.py, test se znovu
neotevírá.
"""

import json
from math import erf, sqrt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from sba_risk.backtest import (CANDIDATES_PATH, COLORS, COMPLETENESS_PATH, FIT_YEARS, FROZEN,
                               MAIN_MARGIN, N_BOOT, PREDICTIONS_PATH, TEST_YEARS, bank_weights,
                               centered_p_value, traffic_light)
from sba_risk.decision import break_even_risk, realized_profit
from sba_risk.features import TARGET, X_y
from sba_risk.model import FIGURES, INFO_PATH, MODELS, SEED
from sba_risk.sense import light_lower
from sba_risk.uncertainty import (bank_bootstrap_deviations, expit, interval_shifts, logit,
                                  time_offsets)

INTERVALS_PATH = FROZEN / "intervals.json"
METRICS_PATH = Path("reports/model_metrics.csv")
CELLS_PATH = Path("reports/assure/coverage_cells.csv")
YEARS_PATH = Path("reports/assure/coverage_years.csv")
RESULTS_PATH = Path("reports/assure/uncertainty_checks.json")
FIGURE_PATH = FIGURES / "10_coverage_2007_08.png"
LEVELS = (0.8, 0.9)
INK = "#1f1f1d"


# ---------- Interval (jen z let 1990–2003, zmrazí se před testem) ----------

def champion_intervals(make_model, past: pd.DataFrame, levels=LEVELS) -> dict:
    """Intervaly championa pro více hladin ze **stejných** odchylek jako v Develop:
    bootstrap po bankách na vzorku 20 000 úvěrů + chyba o 1–3 roky dopředu. Test se nepoužije."""
    sample = past.sample(20_000, random_state=SEED)
    deviations = bank_bootstrap_deviations(make_model, past, X_y(sample)[0])
    offsets = time_offsets(make_model, past, first_cutoff=1992, last_year=FIT_YEARS[1])
    return {f"{level * 100:.0f}": interval_shifts(deviations, offsets["offset"].to_numpy(), level)
            for level in levels}


def freeze_intervals(path: Path = INTERVALS_PATH) -> dict:
    """Spočítá 80% a 90% interval championa a uloží je. Přepočítaný 80% interval musí
    vyjít stejně jako ten zmrazený v candidates.json, jinak postup není stejný."""
    from sba_risk.data import CLEAN_PATH
    from sba_risk.features import add_features, split_by_year

    info = json.loads(INFO_PATH.read_text())
    parts = split_by_year(add_features(pd.read_parquet(CLEAN_PATH)))
    past = pd.concat([parts["train"], parts["valid"]])
    intervals = champion_intervals(lambda: MODELS[info["model"]](**info["params"]), past)
    frozen = json.loads(CANDIDATES_PATH.read_text())["candidates"]["champion"]["shift"]
    for key in ("shift", "low", "high"):
        assert np.isclose(intervals["80"][key], frozen[key]), (intervals["80"], frozen)
    path.write_text(json.dumps({"role": "champion", "fit_years": list(FIT_YEARS),
                                "intervals": intervals}, indent=2) + "\n")
    return intervals


def bounds(risk, shifts: dict) -> tuple[np.ndarray, np.ndarray]:
    """Dolní a horní hranice intervalu kolem posunuté predikce `risk`. Posun už je v riziku
    obsažený, proto se v logitu přičte jen to, o kolik leží hranice pod a nad ním."""
    z = logit(np.asarray(risk, dtype=float))
    return expit(z + shifts["low"] - shifts["shift"]), expit(z + shifts["high"] - shifts["shift"])


# ---------- U1: pokrytí ----------

def coverage_cells(pred: pd.DataFrame, intervals: dict, role: str = "champion",
                   n_bins: int = 10) -> pd.DataFrame:
    """Buňky rok × decil predikce. Pro každou: průměrné riziko, průměrné hranice intervalů
    a skutečný podíl odepsaných. Buňka je „pokrytá“, když skutečnost leží mezi hranicemi."""
    risk = pred[f"risk_{role}"].to_numpy()
    df = pd.DataFrame({"year": pred["year"].to_numpy(), "risk": risk,
                       "actual": pred[TARGET].to_numpy()})
    for name, shifts in intervals.items():
        df[f"low_{name}"], df[f"high_{name}"] = bounds(risk, shifts)
    df["decile"] = df.groupby("year")["risk"].transform(
        lambda r: pd.qcut(r, n_bins, labels=False, duplicates="drop")) + 1
    values = [c for c in df.columns if c not in ("year", "decile")]
    out = df.groupby(["year", "decile"])[values].mean()
    out.insert(0, "loans", df.groupby(["year", "decile"]).size())
    out = out.reset_index()
    for name in intervals:
        out[f"covered_{name}"] = out["actual"].between(out[f"low_{name}"], out[f"high_{name}"])
    return out


def coverage_by_year(pred: pd.DataFrame, intervals: dict, shares: dict,
                     role: str = "champion") -> pd.DataFrame:
    """Totéž za celý rok. Navíc dolní odhad skutečnosti: kdyby chybějící (v roce 2014 ještě
    běžící) úvěry všechny splatily, byl by podíl odepsaných = pozorovaný × část úvěrů v datech."""
    cells = coverage_cells(pred, intervals, role, n_bins=1)
    cells = cells.drop(columns=["decile"] + [c for c in cells if c.startswith("covered_")])
    cells["share_in_data"] = cells["year"].map(shares)
    cells["actual_if_missing_repaid"] = cells["actual"] * cells["share_in_data"]
    return cells


# ---------- U2 a DeLong: nejistota AUC ----------

def normal_cdf(z: float) -> float:
    """Distribuční funkce normálního rozdělení: P(Z ≤ z)."""
    return 0.5 * (1 + erf(z / sqrt(2)))


def delong(y, *scores) -> tuple[np.ndarray, np.ndarray]:
    """AUC několika modelů na stejných úvěrech a jejich kovarianční matice podle DeLonga (1988).

    AUC = pravděpodobnost, že náhodný odepsaný úvěr má vyšší riziko než náhodný splacený.
    Každý odepsaný úvěr dostane číslo „jaký podíl splacených má nižší riziko“, každý splacený
    „jaký podíl odepsaných má vyšší riziko“. AUC je jejich průměr a z jejich rozptylu je chyba.
    Vzorec předpokládá, že úvěry jsou na sobě nezávislé."""
    y = np.asarray(y).astype(bool)
    m, n = y.sum(), (~y).sum()
    pos, neg = [], []
    for s in scores:
        s = np.asarray(s, dtype=float)
        rank_all = pd.Series(s).rank().to_numpy()  # pořadí mezi všemi úvěry (shody = průměr)
        pos.append((rank_all[y] - pd.Series(s[y]).rank().to_numpy()) / n)
        neg.append(1 - (rank_all[~y] - pd.Series(s[~y]).rank().to_numpy()) / m)
    pos, neg = np.array(pos), np.array(neg)
    auc = pos.mean(axis=1)
    cov = np.atleast_2d(np.cov(pos)) / m + np.atleast_2d(np.cov(neg)) / n
    return auc, cov


def auc_drop_test(auc_before: float, auc_now: float, se: float) -> dict:
    """Test AUC podle ECB: S = (AUC při první validaci − AUC teď) / chyba AUC teď.
    Jednostranně: malá p-hodnota = AUC kleslo víc, než vysvětlí náhoda."""
    s = (auc_before - auc_now) / se
    return {"auc_before": auc_before, "auc_now": auc_now, "drop": auc_before - auc_now,
            "se": se, "S": s, "p_value": 1 - normal_cdf(s)}


# ---------- U3, U4: nejistota rozhodnutí ----------

def grey_zone(pred: pd.DataFrame, shifts: dict, lgd: float, margin: float = MAIN_MARGIN,
              role: str = "champion") -> dict:
    """Jisté schválení: i horní hranice je pod prahem. Jisté zamítnutí: i dolní hranice je
    na prahu nebo nad ním. Šedá zóna: práh leží uvnitř intervalu, rozhodnutí je nejisté."""
    threshold = break_even_risk(pred["sba_share"].to_numpy(), margin, lgd)
    low, high = bounds(pred[f"risk_{role}"], shifts)
    sure_approve, sure_reject = high < threshold, low >= threshold
    return {"sure_approve": float(sure_approve.mean()), "sure_reject": float(sure_reject.mean()),
            "grey": float((~sure_approve & ~sure_reject).mean())}


def model_disagreement(pred: pd.DataFrame, lgd: float, margin: float = MAIN_MARGIN) -> dict:
    """U kolika úvěrů rozhodne champion jinak než challenger, a kdo měl pravdu: kolik
    z úvěrů, které schválil jen jeden z nich, se skutečně odepsalo."""
    threshold = break_even_risk(pred["sba_share"].to_numpy(), margin, lgd)
    champion = pred["risk_champion"].to_numpy() < threshold
    challenger = pred["risk_challenger"].to_numpy() < threshold
    y = pred[TARGET].to_numpy()
    only = {"jen champion schválí": champion & ~challenger,
            "jen challenger schválí": ~champion & challenger}
    diff = np.abs(pred["risk_champion"] - pred["risk_challenger"])
    return {
        "share_differ": float((champion != challenger).mean()),
        "groups": {name: {"share": float(ok.mean()), "default_rate": float(y[ok].mean())}
                   for name, ok in only.items()},
        "mean_abs_risk_diff": float(diff.mean()),
        "share_risk_diff_over_10pp": float((diff > 0.10).mean()),
    }


# ---------- Bootstrap po bankách (stejné losování jako v Part I) ----------

def bootstrap_draws(pred: pd.DataFrame, careful_high: np.ndarray, lgd: float,
                    margin: float = MAIN_MARGIN, n_boot: int = N_BOOT,
                    seed: int = SEED) -> pd.DataFrame:
    """Pro každé losování bank: AUC championa a challengera a rozdíl zisku na úvěr mezi
    opatrným pravidlem (schválit, jen když je pod prahem i horní hranice) a běžným pravidlem."""
    y = pred[TARGET].to_numpy()
    champion, challenger = pred["risk_champion"].to_numpy(), pred["risk_challenger"].to_numpy()
    threshold = break_even_risk(pred["sba_share"].to_numpy(), margin, lgd)
    profit = realized_profit(pred, margin)
    careful_gain = profit * (careful_high < threshold) - profit * (champion < threshold)
    rows = []
    for w in bank_weights(pred["bank"], n_boot, seed):
        rows.append({"auc_champion": roc_auc_score(y, champion, sample_weight=w),
                     "auc_challenger": roc_auc_score(y, challenger, sample_weight=w),
                     "careful_minus_normal": (w * careful_gain).sum() / w.sum()})
    return pd.DataFrame(rows)


def careful_rule(pred: pd.DataFrame, careful_high: np.ndarray, draws: pd.DataFrame, lgd: float,
                 margin: float = MAIN_MARGIN) -> dict:
    """Opatrné pravidlo (rezerva na nejistotu) proti běžnému: kolik schválí a rozdíl zisku."""
    threshold = break_even_risk(pred["sba_share"].to_numpy(), margin, lgd)
    normal, careful = pred["risk_champion"].to_numpy() < threshold, careful_high < threshold
    profit = realized_profit(pred, margin)
    diff = (profit * careful - profit * normal).mean()
    d = draws["careful_minus_normal"].to_numpy()
    return {"approved_normal": float(normal.mean()), "approved_careful": float(careful.mean()),
            "diff_per_loan_usd": float(diff), "ci95": np.quantile(d, [0.025, 0.975]).tolist(),
            "diff_total_usd": float(diff * len(pred)), "p_value": centered_p_value(diff, d)}


def auc_uncertainty(pred: pd.DataFrame, draws: pd.DataFrame, develop_auc: float) -> dict:
    """Chyba AUC dvěma způsoby (DeLongův vzorec vs. bootstrap po bankách), test ECB
    a DeLongův test rozdílu champion − challenger na stejných úvěrech."""
    auc, cov = delong(pred[TARGET], pred["risk_champion"], pred["risk_challenger"])
    se_delong = sqrt(cov[0, 0])
    se_boot = float(draws["auc_champion"].std())
    diff = auc[0] - auc[1]
    se_diff_delong = sqrt(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    diff_draws = (draws["auc_champion"] - draws["auc_challenger"]).to_numpy()
    return {
        "champion_auc": float(auc[0]), "challenger_auc": float(auc[1]),
        "se_delong": se_delong, "se_bank_bootstrap": se_boot,
        "design_effect": (se_boot / se_delong) ** 2,
        "ecb_test_bank_bootstrap": auc_drop_test(develop_auc, auc[0], se_boot),
        "ecb_test_delong": auc_drop_test(develop_auc, auc[0], se_delong),
        "difference": {
            "value": float(diff),
            "delong_se": se_diff_delong,
            "delong_p": 2 * (1 - normal_cdf(abs(diff) / se_diff_delong)),
            "bootstrap_ci95": np.quantile(diff_draws, [0.025, 0.975]).tolist(),
            "bootstrap_p": centered_p_value(diff, diff_draws),
        },
    }


# ---------- Registr a graf ----------

def register_u1_u4(cells: pd.DataFrame, auc: dict, grey: dict, disagreement: dict) -> dict:
    """Semafory podle hranic z plánu (assure/TEST_PLAN.md, sekce 7)."""
    coverage = float(cells["covered_90"].mean())
    ecb = auc["ecb_test_bank_bootstrap"]
    if ecb["p_value"] >= 0.05:
        u2 = "zelená"
    else:
        u2 = "oranžová" if ecb["drop"] < 0.05 else "červená"
    return {
        "U1": {"statistic": "podíl buněk rok × decil, kde skutečnost leží v 90% intervalu",
               "value": coverage, "cells": len(cells),
               "coverage_80": float(cells["covered_80"].mean()),
               "light": traffic_light(coverage, green=0.8, red=0.6)},
        "U2": {"statistic": "test AUC podle ECB (SE z bootstrapu po bankách)", **ecb,
               "light": u2},
        "U3": {"statistic": "podíl úvěrů, jejichž 90% interval obsahuje práh (marže 10 %)",
               "value": grey["grey"], **{k: v for k, v in grey.items() if k != "grey"},
               "light": light_lower(grey["grey"], green=0.2, red=0.4)},
        "U4": {"statistic": "podíl úvěrů, u kterých champion a challenger rozhodnou jinak",
               "value": disagreement["share_differ"],
               "light": light_lower(disagreement["share_differ"], green=0.1, red=0.25)},
    }


def plot_coverage(cells: pd.DataFrame, path) -> None:
    """Pro každý rok: 80% a 90% interval championa v 10 skupinách podle predikce
    a skutečný podíl odepsaných. Bod mimo pás = interval skutečnost nepokryl."""
    years = sorted(cells["year"].unique())
    fig, axes = plt.subplots(1, len(years), figsize=(5 * len(years), 4.4), sharey=True)
    color = COLORS["champion"]
    for ax, year in zip(np.atleast_1d(axes), years):
        c = cells[cells["year"] == year]
        x = c["decile"]
        ax.fill_between(x, c["low_90"], c["high_90"], color=color, alpha=0.15, lw=0,
                        label="90% interval")
        ax.fill_between(x, c["low_80"], c["high_80"], color=color, alpha=0.30, lw=0,
                        label="80% interval")
        ax.plot(x, c["risk"], color=color, lw=2, label="riziko podle championa")
        inside = c["covered_90"]
        ax.plot(x[inside], c["actual"][inside], "o", color=INK, ms=7,
                label="skutečnost v 90% intervalu")
        ax.plot(x[~inside], c["actual"][~inside], "o", mfc="white", mec=INK, mew=2, ms=7,
                label="skutečnost mimo interval")
        ax.set_title(f"schváleno {year} ({c['covered_90'].sum()} z {len(c)} skupin pokryto)")
        ax.set_xlabel("skupina podle predikce (1 = nejnižší riziko)")
        ax.set_xticks(range(1, 11))
        ax.grid(color="#e6e6e2")
        ax.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("podíl odepsaných")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    if not PREDICTIONS_PATH.exists():
        raise SystemExit("Nejdřív spusť backtest: uv run python -m sba_risk.backtest")
    if INTERVALS_PATH.exists():
        intervals = json.loads(INTERVALS_PATH.read_text())["intervals"]
    else:  # zmrazuje se jen jednou, jen z let 1990–2003
        intervals = freeze_intervals()
        print(f"Intervaly zmrazeny do {INTERVALS_PATH}")
    for name, s in intervals.items():
        print(f"{name}% interval v logitu: posun {s['shift']:.3f}, od {s['low']:.3f} do {s['high']:.3f}")

    pred = pd.read_parquet(PREDICTIONS_PATH)
    lgd = json.loads(INFO_PATH.read_text())["loss_given_default"]
    completeness = pd.read_csv(COMPLETENESS_PATH)
    shares = dict(zip(completeness["fiscal_year"], completeness["share"]))

    cells = coverage_cells(pred, intervals)
    years = coverage_by_year(pred, intervals, {y: shares[y] for y in TEST_YEARS})
    cells.to_csv(CELLS_PATH, index=False)
    years.to_csv(YEARS_PATH, index=False)
    print("\nZa celý rok: průměrné riziko, intervaly a skutečnost (dolní odhad = chybějící splaceny):")
    print(years.round(3).to_string(index=False))
    print("\nBuňky rok × decil:")
    print(cells.round(3).to_string(index=False))

    _, careful_high = bounds(pred["risk_champion"], intervals["80"])
    draws = bootstrap_draws(pred, careful_high, lgd)
    develop = pd.read_csv(METRICS_PATH).set_index("model")
    info = json.loads(INFO_PATH.read_text())
    auc = auc_uncertainty(pred, draws, float(develop.loc[info["model"], "test_auc"]))
    print(f"\nAUC championa {auc['champion_auc']:.4f}: chyba z DeLonga {auc['se_delong']:.4f}, "
          f"z bootstrapu po bankách {auc['se_bank_bootstrap']:.4f} "
          f"(design effect {auc['design_effect']:.1f})")
    print(f"Test ECB (bootstrap): {auc['ecb_test_bank_bootstrap']}")
    print(f"Test ECB (DeLong):    {auc['ecb_test_delong']}")
    print(f"Rozdíl AUC champion − challenger: {auc['difference']}")

    grey = grey_zone(pred, intervals["90"], lgd)
    disagreement = model_disagreement(pred, lgd)
    careful = careful_rule(pred, careful_high, draws, lgd)
    print(f"\nŠedá zóna (90 %): {grey}")
    print(f"Champion vs. challenger: {disagreement}")
    print(f"Opatrné pravidlo (horní hranice 80 %): {careful}")

    register = register_u1_u4(cells, auc, grey, disagreement)
    for test_id, r in register.items():
        print(f"{test_id}: {r['light']:9} {r['statistic']}: {r.get('value', r.get('p_value'))}")
    RESULTS_PATH.write_text(json.dumps(
        {"register": register, "intervals": intervals, "auc": auc, "grey_zone": grey,
         "model_disagreement": disagreement, "careful_rule": careful, "n_boot": N_BOOT,
         "seed": SEED}, indent=2, ensure_ascii=False, default=float) + "\n")
    FIGURES.mkdir(parents=True, exist_ok=True)
    plot_coverage(cells, FIGURE_PATH)
    print(f"\nUloženo: {CELLS_PATH}, {YEARS_PATH}, {RESULTS_PATH}, {FIGURE_PATH}")


if __name__ == "__main__":
    main()
