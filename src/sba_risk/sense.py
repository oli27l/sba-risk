"""Dává champion smysl? (Model Assurance, Part I – testy T5–T8 z assure/TEST_PLAN.md)

Kontroly championa na odložených úvěrech 2007–08. Predikce bere z backtest.py (test se
znovu neotevírá), nové predikce dělá jen pro směrovou kontrolu se změněným vstupem.

T5 bias po letech: sedí celková úroveň rizika?
T6 relativní bias odvětví: je některé odvětví předpovídané hůř než ostatní? (Holm)
T7 kalibrační regrese, obdoba Mincer–Zarnowitz: logit P(odepsán) = a + b · logit(riziko);
   dokonalý model má a = 0 a b = 1.
T8 směrová kontrola: dvojnásobek zaměstnanců → riziko by nemělo růst.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from sba_risk.backtest import (COLORS, MIN_SEGMENT, N_BOOT, PREDICTIONS_PATH, TEST_YEARS,
                               bank_weights, centered_p_value, holm, load_candidates, test_loans)
from sba_risk.features import FEATURES, TARGET, add_features
from sba_risk.model import FIGURES, SEED
from sba_risk.uncertainty import apply_interval, logit

SENSE_PATH = Path("reports/assure/sense_checks.json")
BIAS_PATH = Path("reports/assure/bias_by_group.csv")
DECILES_PATH = Path("reports/assure/calibration_deciles.csv")
FIGURE_PATH = FIGURES / "9_calibration_2007_08.png"
DIRECTION_TOLERANCE = 0.005  # T8: změna rizika do 0,5 p. b. je šum stromů (plán)


def bias_by_group(pred: pd.DataFrame, column: str, role: str = "champion",
                  n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """Bias = průměrné riziko − skutečný podíl odepsaných ve skupině (záporný = model riziko
    podceňuje). Relativní bias = bias skupiny − bias všech úvěrů: je skupina horší než ostatní?
    Intervaly a p-hodnota relativního biasu z bootstrapu po bankách."""
    codes, labels = pd.factorize(pred[column])
    error = pred[f"risk_{role}"].to_numpy() - pred[TARGET].to_numpy()
    k = len(labels)

    def biases(w):
        n = np.bincount(codes, w, k)
        with np.errstate(invalid="ignore", divide="ignore"):
            bias = np.bincount(codes, w * error, k) / n  # skupina bez vylosované banky → NaN
        return bias, bias - (w * error).sum() / w.sum()

    bias, relative = biases(np.ones(len(error)))
    draws = [biases(w) for w in bank_weights(pred["bank"], n_boot, seed)]
    bias_draws = np.array([d[0] for d in draws])
    rel_draws = np.array([d[1] for d in draws])
    out = pd.DataFrame({
        "group": labels, "loans": np.bincount(codes, minlength=k),
        "mean_risk": np.bincount(codes, pred[f"risk_{role}"], k) / np.bincount(codes, minlength=k),
        "actual": np.bincount(codes, pred[TARGET], k) / np.bincount(codes, minlength=k),
        "bias": bias, "relative_bias": relative,
    })
    out[["bias_low", "bias_high"]] = np.nanpercentile(bias_draws, [2.5, 97.5], axis=0).T
    out[["relative_low", "relative_high"]] = np.nanpercentile(rel_draws, [2.5, 97.5], axis=0).T
    out["p_relative"] = [centered_p_value(relative[g], rel_draws[:, g]) for g in range(k)]
    return out.sort_values("loans", ascending=False, ignore_index=True)


def calibration_regression(y, risk, weights=None) -> dict:
    """Logistická regrese skutečnosti (0/1) na logit(riziko), bez penalizace (C = ∞).
    a = posun celé úrovně, b = sklon. b < 1: model rozdíly mezi úvěry přehání
    (vysoká rizika přestřelí, nízká podstřelí); b > 1: rozdíly podceňuje."""
    fit = LogisticRegression(C=np.inf, max_iter=1000).fit(
        logit(np.asarray(risk)).reshape(-1, 1), y, sample_weight=weights)
    return {"a": float(fit.intercept_[0]), "b": float(fit.coef_[0, 0])}


def calibration_with_interval(pred: pd.DataFrame, role: str = "champion", n_boot: int = N_BOOT,
                              seed: int = SEED) -> dict:
    """Kalibrační regrese na všech úvěrech + 95% interval z bootstrapu po bankách."""
    y, risk = pred[TARGET].to_numpy(), pred[f"risk_{role}"].to_numpy()
    point = calibration_regression(y, risk)
    draws = pd.DataFrame([calibration_regression(y, risk, w)
                          for w in bank_weights(pred["bank"], n_boot, seed)])
    return {name: {"value": point[name], "ci95": list(np.percentile(draws[name], [2.5, 97.5]))}
            for name in ("a", "b")}


def calibration_deciles(pred: pd.DataFrame, role: str = "champion", n_bins: int = 10) -> pd.DataFrame:
    """Pro každý rok: úvěry rozdělené do 10 skupin podle predikce, průměrné riziko vs. skutečnost.
    Odtud je vidět, kde vznikají největší chyby."""
    rows = []
    for year, part in pred.groupby("year"):
        bins = pd.qcut(part[f"risk_{role}"], n_bins, labels=False, duplicates="drop")
        grouped = part.groupby(bins).agg(loans=(TARGET, "size"), mean_risk=(f"risk_{role}", "mean"),
                                         actual=(TARGET, "mean"))
        rows.append(grouped.reset_index(names="decile").assign(year=year))
    out = pd.concat(rows, ignore_index=True)
    out["decile"] += 1
    return out[["year", "decile", "loans", "mean_risk", "actual"]]


def direction_check(model, shift: dict, test: pd.DataFrame, factor: float = 2.0,
                    tolerance: float = DIRECTION_TOLERANCE) -> dict:
    """Každému úvěru vynásobí počet zaměstnanců (ostatní vstupy stejné) a porovná riziko.
    Čekáme, že větší firma nemá vyšší riziko. Úvěry s 0 nebo neznámým počtem zaměstnanců se
    změnou nepohnou, proto je vynecháme."""
    usable = test[test["no_emp"] > 0]
    before = model.predict_proba(usable[FEATURES])[:, 1]
    bigger = add_features(usable.assign(no_emp=usable["no_emp"] * factor))
    after = model.predict_proba(bigger[FEATURES])[:, 1]
    change = (apply_interval(after, shift)["risk"] - apply_interval(before, shift)["risk"]).to_numpy()
    return {"loans": len(change), "share_up": float((change > tolerance).mean()),
            "share_down": float((change < -tolerance).mean()),
            "mean_change": float(change.mean()), "median_change": float(np.median(change))}


def light_lower(value: float, green: float, red: float) -> str:
    """Semafor pro statistiku, kde méně = lépe: < green zelená, > red červená, mezi oranžová."""
    if value < green:
        return "zelená"
    return "červená" if value > red else "oranžová"


def register_t5_t8(years: pd.DataFrame, sectors: pd.DataFrame, calibration: dict,
                   direction: dict, min_segment: int = MIN_SEGMENT) -> dict:
    """Testy T5–T8 s hranicemi přesně podle plánu."""
    worst = years.loc[years["bias"].abs().idxmax()]

    eligible = sectors[sectors["loans"] >= min_segment].set_index("group")
    adjusted = pd.Series(holm(eligible["p_relative"].to_dict())).reindex(eligible.index)
    flagged = eligible[(adjusted < 0.05) & (eligible["relative_bias"].abs() > 0.03)]
    if (flagged["relative_bias"].abs() > 0.06).any():
        light6 = "červená"
    else:
        light6 = "oranžová" if len(flagged) else "zelená"

    b = calibration["b"]["value"]
    light7 = "zelená" if abs(b - 1) <= 0.2 else "oranžová" if abs(b - 1) <= 0.4 else "červená"

    return {
        "T5": {"statistic": "bias = průměrné riziko − skutečný podíl, po rocích (nejhorší rok)",
               "value": {str(r["group"]): r["bias"] for _, r in years.iterrows()},
               "ci95": {str(r["group"]): [r["bias_low"], r["bias_high"]]
                        for _, r in years.iterrows()},
               "light": light_lower(abs(worst["bias"]), green=0.03, red=0.06)},
        "T6": {"statistic": "relativní bias odvětví, Holm přes odvětví s ≥ 1 000 úvěry",
               "sectors_tested": len(eligible),
               "flagged": {g: {"relative_bias": r["relative_bias"], "p_holm": adjusted[g]}
                           for g, r in flagged.iterrows()},
               "largest": eligible["relative_bias"].abs().max(),
               "light": light6},
        "T7": {"statistic": "kalibrační regrese logit P(y = 1) = a + b · logit(riziko)",
               **calibration, "light": light7},
        "T8": {"statistic": "zaměstnanci × 2: podíl úvěrů, u nichž riziko vzroste o > 0,5 p. b.",
               **direction, "light": light_lower(direction["share_up"], green=0.10, red=0.25)},
    }


def plot_calibration_by_year(deciles: pd.DataFrame, path) -> None:
    """Průměrné riziko vs. skutečný podíl odepsaných v 10 skupinách, zvlášť pro 2007 a 2008.
    Body pod úhlopříčkou = model riziko přeceňuje, nad ní = podceňuje."""
    fig, ax = plt.subplots(figsize=(6, 5.2))
    ax.plot([0, 1], [0, 1], color="#9a9a96", lw=1, ls="--", zorder=0)
    styles = {TEST_YEARS[0]: (COLORS["champion"], "o"), TEST_YEARS[1]: (COLORS["challenger"], "s")}
    for year, part in deciles.groupby("year"):
        color, marker = styles[year]
        ax.plot(part["mean_risk"], part["actual"], marker=marker, color=color, lw=2, ms=6,
                label=f"schváleno {year}")
    top = max(deciles["mean_risk"].max(), deciles["actual"].max()) + 0.05
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.text(top * 0.62, top * 0.55, "dokonalá kalibrace", color="#6b6b67", rotation=40,
            ha="center", va="center", fontsize=9)
    ax.set_xlabel("průměrné riziko podle championa (po posunu)")
    ax.set_ylabel("skutečný podíl odepsaných")
    ax.set_title("Kalibrace championa na úvěrech 2007–08\n(10 skupin podle predikce v každém roce)")
    ax.grid(color="#e6e6e2")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    from sba_risk.data import CLEAN_PATH

    if not PREDICTIONS_PATH.exists():
        raise SystemExit("Nejdřív spusť backtest: uv run python -m sba_risk.backtest")
    pred = pd.read_parquet(PREDICTIONS_PATH)

    years = bias_by_group(pred, "year")
    sectors = bias_by_group(pred, "sector")
    pd.concat([years.assign(by="rok"), sectors.assign(by="odvětví")]).to_csv(BIAS_PATH, index=False)
    print("Bias po letech (riziko − skutečnost; záporný = model podceňuje):")
    print(years.round(3).to_string(index=False))
    print("\nRelativní bias odvětví (odvětví − celek):")
    print(sectors[sectors["loans"] >= MIN_SEGMENT].sort_values("relative_bias")
          [["group", "loans", "mean_risk", "actual", "relative_bias", "relative_low",
            "relative_high", "p_relative"]].round(3).to_string(index=False))

    calibration = calibration_with_interval(pred)
    print(f"\nKalibrační regrese: a = {calibration['a']['value']:.3f}, "
          f"b = {calibration['b']['value']:.3f} (95% interval {calibration['b']['ci95']})")
    deciles = calibration_deciles(pred)
    deciles.to_csv(DECILES_PATH, index=False)
    plot_calibration_by_year(deciles, FIGURE_PATH)

    champion = load_candidates()["champion"]
    test = test_loans(add_features(pd.read_parquet(CLEAN_PATH)))
    direction = direction_check(champion["model"], champion["shift"], test)
    print(f"\nSměrová kontrola (zaměstnanci × 2): {direction}")

    register = register_t5_t8(years, sectors, calibration, direction)
    for test_id, r in register.items():
        print(f"{test_id}: {r['light']}")
    SENSE_PATH.write_text(json.dumps({"register": register, "n_boot": N_BOOT, "seed": SEED},
                                     indent=2, ensure_ascii=False, default=float) + "\n")
    print(f"\nUloženo: {BIAS_PATH}, {DECILES_PATH}, {SENSE_PATH}, {FIGURE_PATH}")


if __name__ == "__main__":
    main()
