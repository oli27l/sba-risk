"""Backtest zmrazených kandidátů (Model Assurance, Part I).

Plán testů je v assure/TEST_PLAN.md a vznikl dřív než výsledky
(commit „Add assurance test plan (Part I)“ v git log, před tagem assure-frozen).
Poctivý test jsou úvěry schválené 2007–08: roky 2004–06 jsme použili při vývoji.

1. completeness(): kolik úvěrů z let 2006–08 v datech je proti oficiálním počtům SBA
   (kontrola dat, žádný model se na test nedívá),
2. freeze(): challenger a benchmark naučené na stejných letech jako champion + jejich posun
   stejným postupem, uložené do assure/frozen/ i s otiskem SHA-256,
3. predict_test(): jediné otevření testu – predikce všech kandidátů, uložené a dál jen čtené,
4. backtest(): AUC, Brier a log loss celkem a po segmentech s intervalem z bootstrapu po
   bankách; z toho testy T1 a T2 z plánu,
5. decision_comparison(): kolik by banka vydělala s pravidlem každého kandidáta – párově na
   týchž úvěrech, p-hodnota z bootstrapu po bankách, Holmova korekce; testy T3 a T4.
"""

import hashlib
import json
import os
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from sba_risk.decision import MARGINS, break_even_risk, realized_profit
from sba_risk.features import SPLITS, TARGET, X_y
from sba_risk.model import FIGURES, INFO_PATH, METRICS_PATH, MODEL_PATH, MODELS, SEED
from sba_risk.uncertainty import (MISSING_BANK, UNCERTAINTY_PATH, apply_interval,
                                  bank_bootstrap_deviations, interval_shifts, time_offsets)

FROZEN = Path("assure/frozen")
CANDIDATES_PATH = FROZEN / "candidates.json"
COMPLETENESS_PATH = Path("reports/assure/completeness.csv")
FIT_YEARS = (SPLITS["train"][0], SPLITS["valid"][1])
TEST_YEARS = (2007, 2008)
ROLES = ("champion", "challenger", "benchmark")

# Predikce pro jednotlivé úvěry jsou z dat Kaggle → jen lokálně (data/ je mimo git).
PREDICTIONS_PATH = Path("data/assure_test_predictions.parquet")
SEGMENTS_PATH = Path("reports/assure/backtest_segments.csv")
DECISION_BACKTEST_PATH = Path("reports/assure/decision_backtest.csv")
BACKTEST_PATH = Path("reports/assure/backtest.json")
FIGURE_PATH = FIGURES / "8_backtest_auc_by_segment.png"
N_BOOT = 1000
MIN_SEGMENT = 1000  # odvětví s menším počtem úvěrů nehodnotíme zvlášť
MAIN_MARGIN = 0.10
WORTH_IT_USD = 100  # T3: rozdíl zisku na úvěr, od kterého se složitější model vyplatí (plán)
COMPARISONS = (("champion", "challenger"), ("champion", "schválit vše"),
               ("challenger", "schválit vše"), ("benchmark", "schválit vše"))
COLORS = {"champion": "#2a78d6", "challenger": "#eb6834", "benchmark": "#1baf7a"}
MARKERS = {"champion": "o", "challenger": "s", "benchmark": "^"}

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


def test_loans(df: pd.DataFrame) -> pd.DataFrame:
    """Úvěry schválené v testovacích letech (2007–08)."""
    return df[df["approval_date"].dt.year.between(*TEST_YEARS)]


def predict_test(test: pd.DataFrame, candidates: dict) -> pd.DataFrame:
    """Predikce všech kandidátů na testu, posunuté stejně jako v balíčku (`risk`).
    Spolu s nimi údaje, podle kterých se hodnotí segmenty a zisk."""
    out = test[["loan_id", "bank", "sector", "gr_appv", "sba_share", "new_business",
                "chgoff_prin_gr", TARGET]].reset_index(drop=True)
    out["year"] = test["approval_date"].dt.year.to_numpy()
    X = X_y(test)[0]
    for role, c in candidates.items():
        p = c["model"].predict_proba(X)[:, 1]
        out[f"risk_{role}"] = apply_interval(p, c["shift"])["risk"].to_numpy()
    return out


def scores(y, risk, weights=None) -> dict:
    """AUC (pořadí), Brier a log loss (přesnost pravděpodobností). Váha 2 = úvěr dvakrát."""
    return {"auc": roc_auc_score(y, risk, sample_weight=weights),
            "brier": brier_score_loss(y, risk, sample_weight=weights),
            "log_loss": log_loss(y, risk, sample_weight=weights, labels=[0, 1])}


def bank_weights(banks: pd.Series, n_boot: int = N_BOOT, seed: int = SEED):
    """Bootstrap po bankách: n_boot× vylosuje banky s opakováním. Váha úvěru = kolikrát byla
    jeho banka vylosována (úvěry jedné banky nejsou nezávislé, proto losujeme celé banky)."""
    codes, _ = pd.factorize(banks.fillna(MISSING_BANK))
    n = codes.max() + 1
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        yield np.bincount(rng.integers(0, n, n), minlength=n)[codes]


def thousands(x: float) -> str:
    """Číslo s mezerou mezi tisíci, jak se píše česky: 4000 → „4 000“."""
    return f"{x:,.0f}".replace(",", " ")


def segments(pred: pd.DataFrame, min_segment: int = MIN_SEGMENT) -> dict[str, np.ndarray]:
    """Skupiny úvěrů, ve kterých chybu hlásíme zvlášť: rok, výše úvěru, nová firma, odvětví."""
    masks = {"celkem": np.ones(len(pred), dtype=bool)}
    for year in TEST_YEARS:
        masks[f"rok {year}"] = (pred["year"] == year).to_numpy()
    quarter = pd.qcut(pred["gr_appv"], 4, labels=False)
    for q in range(4):
        amounts = pred.loc[quarter == q, "gr_appv"]
        low, high = thousands(amounts.min() / 1000), thousands(amounts.max() / 1000)
        masks[f"částka {low}–{high} tis. USD"] = (quarter == q).to_numpy()
    masks["nová firma"] = (pred["new_business"] == 1).to_numpy()
    masks["stávající firma"] = (pred["new_business"] == 0).to_numpy()
    for sector, n in pred["sector"].value_counts().items():
        if n >= min_segment:
            masks[str(sector)] = (pred["sector"] == sector).to_numpy()
    return masks


def backtest(pred: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED,
             min_segment: int = MIN_SEGMENT) -> pd.DataFrame:
    """Metriky každého kandidáta v každém segmentu s 95% intervalem z bootstrapu po bankách.
    Brier skill = 1 − Brier kandidáta / Brier benchmarku, ze stejných bootstrapových vzorků
    (párově), takže interval zahrnuje i to, že oba modely hodnotíme na týchž úvěrech."""
    masks = segments(pred, min_segment)
    y = pred[TARGET].to_numpy()
    risk = {role: pred[f"risk_{role}"].to_numpy() for role in ROLES}
    boot = {(seg, role, m): np.full(n_boot, np.nan)
            for seg in masks for role in ROLES for m in ("auc", "brier", "log_loss")}
    for b, w in enumerate(bank_weights(pred["bank"], n_boot, seed)):
        for seg, mask in masks.items():
            drawn = y[mask][w[mask] > 0]
            if drawn.size == 0 or drawn.min() == drawn.max():
                continue  # ve vzorku jen splacené nebo jen odepsané → AUC nejde spočítat
            for role in ROLES:
                for m, v in scores(y[mask], risk[role][mask], w[mask]).items():
                    boot[seg, role, m][b] = v

    rows = []
    for seg, mask in masks.items():
        base = {"segment": seg, "loans": int(mask.sum()), "default_rate": y[mask].mean()}
        point = {role: scores(y[mask], risk[role][mask]) for role in ROLES}
        for role in ROLES:
            metrics = dict(point[role])
            draws = {m: boot[seg, role, m] for m in metrics}
            metrics["brier_skill"] = 1 - point[role]["brier"] / point["benchmark"]["brier"]
            draws["brier_skill"] = 1 - boot[seg, role, "brier"] / boot[seg, "benchmark", "brier"]
            for m, value in metrics.items():
                low, high = np.nanpercentile(draws[m], [2.5, 97.5])
                rows.append({**base, "role": role, "metric": m, "value": value,
                             "low": low, "high": high})
    return pd.DataFrame(rows)


def traffic_light(value: float, green: float, red: float) -> str:
    """Semafor pro statistiku, kde víc = lépe: ≥ green zelená, < red červená, mezi oranžová."""
    if value >= green:
        return "zelená"
    return "červená" if value < red else "oranžová"


def register_t1_t2(table: pd.DataFrame) -> dict:
    """Testy T1 a T2 s hranicemi přesně podle plánu (assure/TEST_PLAN.md)."""
    get = table.set_index(["segment", "role", "metric"])
    skill = get.loc[("celkem", "champion", "brier_skill")]
    auc = {year: get.loc[(f"rok {year}", "champion", "auc")] for year in TEST_YEARS}
    worst = min(a["value"] for a in auc.values())
    return {
        "T1": {"statistic": "Brier skill championa proti benchmarku", "value": skill["value"],
               "ci95": [skill["low"], skill["high"]],
               "light": traffic_light(skill["value"], green=0.10, red=0.03)},
        "T2": {"statistic": "AUC championa po rocích (nejhorší rok rozhoduje)",
               "value": {str(y): a["value"] for y, a in auc.items()},
               "ci95": {str(y): [a["low"], a["high"]] for y, a in auc.items()},
               "light": traffic_light(worst, green=0.65, red=0.60)},
    }


def winners_curse(table: pd.DataFrame) -> pd.DataFrame:
    """AUC vítěze na validaci (podle ní byl vybrán), na testu z Develop a na novém testu."""
    develop = pd.read_csv(METRICS_PATH).set_index("model")
    test = table[(table["segment"] == "celkem") & (table["metric"] == "auc")].set_index("role")
    names = {"champion": "boosting", "challenger": "logit", "benchmark": "baseline"}
    return pd.DataFrame([{
        "role": role, "model": name,
        "valid_2001_03": develop.loc[name, "valid_auc"],
        "develop_test_2004_06": develop.loc[name, "test_auc"],
        "assure_test_2007_08": test.loc[role, "value"],
    } for role, name in names.items()])


def approvals(pred: pd.DataFrame, margin: float, lgd: float) -> dict[str, np.ndarray]:
    """Kdo by úvěr schválil: každý kandidát podle svého rizika jako v balíčku (riziko < práh
    `break_even`), k tomu „schválit vše“ – jak banky ve skutečnosti rozhodly."""
    threshold = break_even_risk(pred["sba_share"].to_numpy(), margin, lgd)
    out = {role: pred[f"risk_{role}"].to_numpy() < threshold for role in ROLES}
    out["schválit vše"] = np.ones(len(pred), dtype=bool)
    return out


def centered_p_value(estimate: float, draws: np.ndarray) -> float:
    """Oboustranná p-hodnota z bootstrapu. Rozdělení bootstrapových průměrů posuneme tak, aby
    jeho střed byl 0 (= „rozdíl neexistuje“), a zjistíme, jak často je posunutá hodnota aspoň
    tak daleko od nuly jako náš odhad. +1 v čitateli i jmenovateli: p nikdy nevyjde přesně 0."""
    draws = draws[~np.isnan(draws)]
    return (1 + np.sum(np.abs(draws - estimate) >= abs(estimate))) / (1 + len(draws))


def decision_comparison(pred: pd.DataFrame, lgd: float, margins=MARGINS, n_boot: int = N_BOOT,
                        seed: int = SEED) -> pd.DataFrame:
    """Rozdíl skutečného zisku banky mezi dvěma pravidly na týchž úvěrech (párově).

    Pro každý úvěr: rozdíl = zisk úvěru × (schválil A − schválil B). Když oba rozhodnou stejně,
    rozdíl je 0. Když A zamítne odepsaný úvěr, který B schválil, A ušetří ztrátu. Průměr
    rozdílů na úvěr a jeho interval z bootstrapu po bankách; p-hodnota viz centered_p_value."""
    periods = {"celkem": np.ones(len(pred), dtype=bool),
               **{f"rok {y}": (pred["year"] == y).to_numpy() for y in TEST_YEARS}}
    periods = {name: mask for name, mask in periods.items() if mask.any()}
    diffs, shares = {}, {}
    for margin in margins:
        profit = realized_profit(pred, margin)
        approve = approvals(pred, margin, lgd)
        for a, b in COMPARISONS:
            diffs[margin, a, b] = profit * (approve[a].astype(int) - approve[b].astype(int))
            shares[margin, a, b] = approve[a], approve[b]

    boot = {(key, period): np.full(n_boot, np.nan) for key in diffs for period in periods}
    for i, w in enumerate(bank_weights(pred["bank"], n_boot, seed)):
        for period, mask in periods.items():
            wm = w[mask]
            if wm.sum() == 0:
                continue  # z tohoto období se nevylosovala žádná banka
            for key, d in diffs.items():
                boot[key, period][i] = (wm * d[mask]).sum() / wm.sum()

    rows = []
    for (margin, a, b), d in diffs.items():
        for period, mask in periods.items():
            per_loan = d[mask].mean()
            draws = boot[(margin, a, b), period]
            low, high = np.nanpercentile(draws, [2.5, 97.5])
            rows.append({"margin": margin, "period": period, "model_a": a, "model_b": b,
                         "approved_a": shares[margin, a, b][0][mask].mean(),
                         "approved_b": shares[margin, a, b][1][mask].mean(),
                         "diff_total_usd": d[mask].sum(), "diff_per_loan": per_loan,
                         "low": low, "high": high, "p_value": centered_p_value(per_loan, draws)})
    return pd.DataFrame(rows)


def holm(p_values: dict[str, float]) -> dict[str, float]:
    """Holmova korekce pro více testů najednou: nejmenší p vynásobíme počtem testů m, druhou
    nejmenší (m − 1) atd.; upravená p nesmí být menší než předchozí. Pak porovnáme s 0,05."""
    adjusted, running = {}, 0.0
    for k, key in enumerate(sorted(p_values, key=p_values.get)):
        running = max(running, min(1.0, (len(p_values) - k) * p_values[key]))
        adjusted[key] = running
    return adjusted


def register_t3_t4(table: pd.DataFrame, margin: float = MAIN_MARGIN) -> dict:
    """Testy T3 a T4 podle plánu; p-hodnoty T3 a T4 jsou jedna rodina pro Holmovu korekci.
    Champion významně horší než challenger (záporný rozdíl) bereme jako červenou – podle plánu
    se pak championem stává challenger."""
    get = table[table["period"] == "celkem"].set_index(["margin", "model_a", "model_b"])
    t3 = get.loc[(margin, "champion", "challenger")]
    t4 = get.loc[(margin, "champion", "schválit vše")]
    adjusted = holm({"T3": t3["p_value"], "T4": t4["p_value"]})

    if adjusted["T3"] >= 0.05 or t3["diff_per_loan"] < 0:
        light3 = "červená"
    else:
        light3 = "zelená" if t3["diff_per_loan"] >= WORTH_IT_USD else "oranžová"

    all_margins = get.xs(("champion", "schválit vše"), level=["model_a", "model_b"])
    if adjusted["T4"] >= 0.05 or t4["diff_per_loan"] <= 0:
        light4 = "červená"
    else:
        light4 = "zelená" if (all_margins["diff_per_loan"] > 0).all() else "oranžová"

    def summary(row, test_id):
        return {"diff_per_loan_usd": row["diff_per_loan"], "ci95": [row["low"], row["high"]],
                "diff_total_usd": row["diff_total_usd"], "p_value": row["p_value"],
                "p_holm": adjusted[test_id]}
    return {
        "T3": {"statistic": f"zisk champion − challenger na úvěr (marže {margin:.0%})",
               **summary(t3, "T3"), "light": light3},
        "T4": {"statistic": f"zisk champion − schválit vše na úvěr (marže {margin:.0%})",
               **summary(t4, "T4"),
               "diff_per_loan_by_margin": {f"{m:.0%}": v for m, v in
                                           all_margins["diff_per_loan"].items()},
               "light": light4},
    }


def plot_auc_by_segment(table: pd.DataFrame, path) -> None:
    """AUC všech kandidátů po segmentech s 95% intervalem. Čáry = hranice T2 z plánu."""
    auc = table[table["metric"] == "auc"]
    order = list(dict.fromkeys(auc["segment"]))
    fig, ax = plt.subplots(figsize=(8, 0.38 * len(order) + 1.2))
    for i, role in enumerate(ROLES):
        rows = auc[auc["role"] == role].set_index("segment").loc[order]
        pos = np.arange(len(order)) + (i - 1) * 0.22
        ax.errorbar(rows["value"], pos, xerr=[rows["value"] - rows["low"], rows["high"] - rows["value"]],
                    fmt=MARKERS[role], color=COLORS[role], ms=5, lw=1.5, capsize=0, label=role)
    for x, style in ((0.5, ":"), (0.60, "--"), (0.65, "--")):
        ax.axvline(x, color="#9a9a96", lw=1, ls=style, zorder=0)
    loans = auc.drop_duplicates("segment").set_index("segment")["loans"]
    ax.set_yticks(np.arange(len(order)), [f"{s} ({thousands(loans[s])})" for s in order])
    ax.invert_yaxis()
    ax.set_xlabel("AUC (0,5 = náhoda; čárkovaně hranice T2: 0,60 a 0,65)")
    ax.set_title("AUC na úvěrech 2007–08 po segmentech\n(95% interval, bootstrap po bankách)",
                 pad=30)
    ax.grid(axis="x", color="#e6e6e2")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    from sba_risk.data import CLEAN_PATH
    from sba_risk.features import add_features, split_by_year

    df = add_features(pd.read_parquet(CLEAN_PATH))
    table = completeness(df)
    print("Úvěry v datech proti oficiálnímu počtu SBA 7(a) (fiskální roky):")
    print(table.to_string(index=False, formatters={"share": "{:.0%}".format}))
    COMPLETENESS_PATH.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(COMPLETENESS_PATH, index=False)

    if not CANDIDATES_PATH.exists():  # zmrazuje se jen jednou
        parts = split_by_year(df)
        past = pd.concat([parts["train"], parts["valid"]])
        result = freeze(past)
        # Kontrola, že „stejný postup“ je opravdu stejný: přepočítaný posun championa = uložený.
        info = json.loads(INFO_PATH.read_text())
        check = recalibration_shift(lambda: MODELS[info["model"]](**info["params"]), past)
        saved = result["candidates"]["champion"]["shift"]
        assert np.isclose(check["shift"], saved["shift"]), (check, saved)
        CANDIDATES_PATH.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        print(f"\nZmrazeno do {CANDIDATES_PATH}")

    # Test se otevírá jednou: predikce se uloží a při dalším spuštění se jen načtou.
    if PREDICTIONS_PATH.exists():
        pred = pd.read_parquet(PREDICTIONS_PATH)
        print(f"\nTest už byl otevřen – čtu uložené predikce z {PREDICTIONS_PATH}")
    else:
        pred = predict_test(test_loans(df), load_candidates())
        pred.to_parquet(PREDICTIONS_PATH)
        print(f"\nTest otevřen poprvé – predikce uloženy do {PREDICTIONS_PATH}")

    table = backtest(pred)
    table.to_csv(SEGMENTS_PATH, index=False)
    overall = table[table["segment"].isin(["celkem", *[f"rok {y}" for y in TEST_YEARS]])]
    print("\nCelkem a po rocích (95% interval z bootstrapu po bankách):")
    print(overall.pivot_table(index=["segment", "role"], columns="metric", values="value",
                              sort=False).round(3).to_string())

    curse = winners_curse(table)
    print("\nAUC: validace → test v Develop → nový test")
    print(curse.round(3).to_string(index=False))

    lgd = json.loads(INFO_PATH.read_text())["loss_given_default"]
    decisions = decision_comparison(pred, lgd)
    decisions.to_csv(DECISION_BACKTEST_PATH, index=False)
    print(f"\nZisk: rozdíl mezi pravidly na úvěr v USD (LGD {lgd:.3f}, celkem 2007–08):")
    print(decisions[decisions["period"] == "celkem"].round(3).to_string(index=False))

    register = {**register_t1_t2(table), **register_t3_t4(decisions)}
    for test_id, r in register.items():
        value = r.get("value", r.get("diff_per_loan_usd"))
        print(f"{test_id}: {r['light']:9} {r['statistic']}: {value}")
    BACKTEST_PATH.write_text(json.dumps(
        {"register": register, "winners_curse": curse.to_dict(orient="records"),
         "n_boot": N_BOOT, "seed": SEED}, indent=2, ensure_ascii=False, default=float) + "\n")
    FIGURES.mkdir(parents=True, exist_ok=True)
    plot_auc_by_segment(table, FIGURE_PATH)
    print(f"\nUloženo: {SEGMENTS_PATH}, {DECISION_BACKTEST_PATH}, {BACKTEST_PATH}, {FIGURE_PATH}")


if __name__ == "__main__":
    main()
