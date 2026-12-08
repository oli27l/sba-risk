"""Kde champion přestává být důvěryhodný? (Model Assurance, Part III – testy S1–S3)

1. Kde končí data: rozsah vstupů při učení (1990–2003), kolik úvěrů 2007–08 leží mimo
   a co champion predikuje pro úvěr 5 mil. USD, který je mimo data.
2. S1 posunul se svět? PSI každého vstupu (1990–2003 proti 2007–08).
3. S2 reverse stress test: o kolik musí skutečné riziko vzrůst, aby schválené úvěry
   přestaly vydělávat?
4. S3 pesimistický scénář „rok 2007 znovu“: riziko i ztráta při odepsání jako v letech 2007–08.

Zisk je tady **očekávaný** (z pravděpodobností), ne skutečný: ptáme se „co kdyby“.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sba_risk.backtest import (COLORS, MAIN_MARGIN, PREDICTIONS_PATH, TEST_YEARS, load_candidates,
                               test_loans, thousands)
from sba_risk.decision import break_even_risk, loss_given_default, realized_profit
from sba_risk.features import FEATURES, TARGET
from sba_risk.model import FIGURES, INFO_PATH, SEED
from sba_risk.uncertainty import apply_interval, expit, logit
from sba_risk.uncertainty_check import INTERVALS_PATH, INK, bounds

INPUTS_PATH = Path("reports/assure/data_range.csv")
AMOUNT_PATH = Path("reports/assure/amount_curve.csv")
AMOUNT_BINS_PATH = Path("reports/assure/amount_bins.csv")
STRESS_PATH = Path("reports/assure/stress_curve.csv")
RESULTS_PATH = Path("reports/assure/stress.json")
AMOUNT_FIGURE = FIGURES / "11_amount_outside_data.png"
STRESS_FIGURE = FIGURES / "12_reverse_stress.png"
OUTSIDE_AMOUNT = 5_000_000  # strop programu 7(a) od roku 2010 (Small Business Jobs Act)
PSI_BIG = 0.25
# Vstup modelu → sloupec v datech, pro který známe rozsah učení (model_info.json).
RAW = {"log_gr_appv": "gr_appv", "sba_share": "sba_share", "log_no_emp": "no_emp",
       "create_job": "create_job", "retained_job": "retained_job"}
RULES = ("běžné pravidlo", "opatrné pravidlo", "schválit vše")
RULE_COLORS = {"běžné pravidlo": COLORS["champion"], "opatrné pravidlo": COLORS["benchmark"],
               "schválit vše": "#9a9a96"}


# ---------- 1. Kde končí data, S1 ----------

def psi(expected: pd.Series, actual: pd.Series, bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index: jak moc se rozdělení vstupu změnilo.

    Hodnoty se rozdělí do skupin (u čísel 10 skupin podle percentilů starých dat, u kategorií
    každá kategorie zvlášť). PSI = součet (nový podíl − starý podíl) · ln(nový / starý).
    0 = beze změny; nad 0,25 se v bankách mluví o velkém posunu."""
    if pd.api.types.is_numeric_dtype(expected) and expected.nunique() > bins:
        edges = np.unique(expected.quantile(np.linspace(0, 1, bins + 1)).to_numpy())
        edges[0], edges[-1] = -np.inf, np.inf
        expected, actual = pd.cut(expected, edges), pd.cut(actual, edges)
    e = expected.astype(str).value_counts(normalize=True)
    a = actual.astype(str).value_counts(normalize=True)
    e, a = e.align(a, fill_value=0)
    e, a = e.clip(lower=eps), a.clip(lower=eps)
    return float(((a - e) * np.log(a / e)).sum())


def input_table(past: pd.DataFrame, test: pd.DataFrame, ranges: dict,
                features=FEATURES) -> pd.DataFrame:
    """Pro každý vstup modelu: co model viděl při učení, jak vypadají úvěry 2007–08 a PSI."""
    rows = []
    for feature in features:
        row = {"input": feature, "psi": psi(past[feature], test[feature])}
        if feature in RAW:
            column = RAW[feature]
            low, high = ranges["numeric"][column]
            row.update({"column": column, "train_low": low, "train_high": high,
                        "test_below": float((test[column] < low).mean()),
                        "test_above": float((test[column] > high).mean()),
                        "train_median": float(past[column].median()),
                        "test_median": float(test[column].median())})
        elif pd.api.types.is_numeric_dtype(past[feature]):
            row.update({"train_share_1": float(past[feature].mean()),
                        "test_share_1": float(test[feature].mean())})
        else:
            seen = set(past[feature].dropna())
            new = sorted(set(test[feature].dropna()) - seen)
            row.update({"categories_seen": len(seen), "new_categories": ", ".join(new)})
        rows.append(row)
    return pd.DataFrame(rows)


def amount_curve(model, shift: dict, loans: pd.DataFrame, amounts) -> pd.DataFrame:
    """Průměrné riziko championa, když všem úvěrům nastavíme stejnou částku a ostatní údaje
    necháme. Ukazuje, co model dělá podél částky, i za hranicí dat (partial dependence)."""
    X = loans[FEATURES]
    rows = []
    for amount in amounts:
        p = model.predict_proba(X.assign(log_gr_appv=np.log(amount)))[:, 1]
        rows.append({"amount": float(amount), "risk": float(apply_interval(p, shift)["risk"].mean())})
    return pd.DataFrame(rows)


def amount_bins(pred: pd.DataFrame, high: float) -> pd.DataFrame:
    """Skutečné úvěry 2007–08 podle částky: riziko championa vs. skutečnost. Poslední
    skupina jsou úvěry nad hranicí učení – tam vidíme, jestli model mimo data sedí."""
    edges = [0, 50_000, 150_000, 500_000, high, np.inf]
    labels = ["do 50 tis.", "50–150 tis.", "150–500 tis.", f"500 tis.–{thousands(high)}",
              f"nad {thousands(high)}"]
    groups = pd.cut(pred["gr_appv"], edges, labels=labels, right=True)
    out = pred.groupby(groups, observed=True).agg(
        loans=(TARGET, "size"), median_amount=("gr_appv", "median"),
        mean_risk=("risk_champion", "mean"), actual=(TARGET, "mean"))
    return out.reset_index(names="amount")


# ---------- S2, S3: reverse stress test a scénář ----------

def expected_profit(risk, amount, sba_share, approved, delta: float, lgd: float,
                    margin: float = MAIN_MARGIN) -> float:
    """Očekávaný zisk banky v USD na jednu žádost, když je skutečné riziko v logitu o `delta`
    vyšší, než říká model. Splacený úvěr vynese marži, odepsaný stojí LGD · nekrytou část.
    Zamítnuté úvěry: zisk 0. Průměr je přes všechny žádosti, aby šla pravidla porovnat."""
    q = expit(logit(np.asarray(risk, dtype=float)) + delta)
    amount, sba_share = np.asarray(amount), np.asarray(sba_share)
    per_loan = amount * ((1 - q) * margin - q * lgd * (1 - sba_share))
    return float((per_loan * np.asarray(approved)).sum() / len(q))


def find_zero(f, low: float = -5.0, high: float = 5.0, tol: float = 1e-6) -> float:
    """Najde x, kde klesající funkce f protne nulu (půlení intervalu).
    Když je f všude kladná, vrátí nekonečno; když všude záporná, −nekonečno."""
    if f(high) > 0:
        return np.inf
    if f(low) <= 0:
        return -np.inf
    while high - low > tol:
        mid = (low + high) / 2
        low, high = (mid, high) if f(mid) > 0 else (low, mid)
    return (low + high) / 2


def matching_shift(risk, target: float) -> float:
    """Posun v logitu, při kterém se průměrné riziko rovná `target` (např. skutečnému podílu
    odepsaných v roce 2007). Tak převedeme „krizi jako 2007“ na jedno číslo δ."""
    z = logit(np.asarray(risk, dtype=float))
    return find_zero(lambda d: target - expit(z + d).mean())


def rule_approvals(pred: pd.DataFrame, careful_high, lgd: float,
                   margin: float = MAIN_MARGIN) -> dict[str, np.ndarray]:
    """Běžné pravidlo: riziko < práh. Opatrné: i horní hranice 80% intervalu < práh."""
    threshold = break_even_risk(pred["sba_share"].to_numpy(), margin, lgd)
    return {"běžné pravidlo": pred["risk_champion"].to_numpy() < threshold,
            "opatrné pravidlo": np.asarray(careful_high) < threshold,
            "schválit vše": np.ones(len(pred), dtype=bool)}


def stress(pred: pd.DataFrame, approvals: dict, lgd: float, deltas,
           margin: float = MAIN_MARGIN) -> pd.DataFrame:
    """Křivka reverse stress testu: pro každé δ průměrné skutečné riziko a očekávaný zisk
    na žádost u každého pravidla."""
    risk = pred["risk_champion"].to_numpy()
    rows = []
    for delta in deltas:
        row = {"delta": float(delta), "mean_risk": float(expit(logit(risk) + delta).mean())}
        for rule, ok in approvals.items():
            row[rule] = expected_profit(risk, pred["gr_appv"], pred["sba_share"], ok, delta,
                                        lgd, margin)
        rows.append(row)
    return pd.DataFrame(rows)


def break_points(pred: pd.DataFrame, approvals: dict, lgd: float,
                 margin: float = MAIN_MARGIN) -> dict:
    """δ*, při kterém očekávaný zisk pravidla klesne na nulu, a o kolik by muselo vzrůst LGD
    (při δ = 0), aby se stalo totéž. Zisk = A − k · B, takže k* = A / B."""
    risk = pred["risk_champion"].to_numpy()
    out = {}
    for rule, ok in approvals.items():
        def profit(delta, lgd=lgd):
            return expected_profit(risk, pred["gr_appv"], pred["sba_share"], ok, delta, lgd, margin)
        gain = expected_profit(risk, pred["gr_appv"], pred["sba_share"], ok, 0.0, 0.0, margin)
        loss = gain - profit(0.0)
        out[rule] = {"delta_star": find_zero(profit),
                     "mean_risk_at_break": float(expit(logit(risk) + find_zero(profit)).mean()),
                     "lgd_multiplier_star": gain / loss if loss > 0 else np.inf}
    return out


def scenario(pred: pd.DataFrame, approvals: dict, delta: float, lgd: float,
             margin: float = MAIN_MARGIN) -> dict:
    """Očekávaný zisk na žádost a podíl schválených u každého pravidla ve scénáři."""
    risk = pred["risk_champion"].to_numpy()
    return {rule: {"approved": float(ok.mean()),
                   "profit_per_loan": expected_profit(risk, pred["gr_appv"], pred["sba_share"],
                                                      ok, delta, lgd, margin)}
            for rule, ok in approvals.items()}


def register_s1_s3(inputs: pd.DataFrame, points: dict, delta_2007: float, crisis: dict) -> dict:
    """Semafory podle hranic z plánu (assure/TEST_PLAN.md, sekce 10)."""
    big = inputs.loc[inputs["psi"] > PSI_BIG, ["input", "psi"]]
    s1 = "zelená" if big.empty else ("oranžová" if len(big) <= 2 else "červená")
    delta_star = points["běžné pravidlo"]["delta_star"]
    if delta_star >= 1.5 * delta_2007:
        s2 = "zelená"
    else:
        s2 = "oranžová" if delta_star >= delta_2007 else "červená"
    normal = crisis["běžné pravidlo"]["profit_per_loan"]
    everything = crisis["schválit vše"]["profit_per_loan"]
    if normal > 0:
        s3 = "zelená"
    else:
        s3 = "oranžová" if normal > everything else "červená"
    return {
        "S1": {"statistic": "počet vstupů s PSI > 0,25 (1990–2003 vs. 2007–08)",
               "value": len(big), "inputs": dict(zip(big["input"], big["psi"])), "light": s1},
        "S2": {"statistic": "δ*, při kterém očekávaný zisk schválených úvěrů klesne na 0",
               "value": delta_star, "delta_2007": delta_2007,
               "ratio": delta_star / delta_2007, "light": s2},
        "S3": {"statistic": "očekávaný zisk na žádost ve scénáři „rok 2007 znovu“ (USD)",
               "value": normal, "approve_all": everything, "light": s3},
    }


# ---------- Grafy ----------

def plot_amount(curve: pd.DataFrame, bins: pd.DataFrame, low: float, high: float, path) -> None:
    """Riziko championa podle částky (ostatní údaje beze změny) a skutečnost 2007–08."""
    fig, ax = plt.subplots(figsize=(7, 4.4))
    top = max(curve["risk"].max(), bins["actual"].max()) + 0.08
    for start, end in ((curve["amount"].min(), low), (high, curve["amount"].max())):
        ax.axvspan(start, end, color="#ececea", lw=0, zorder=0)
    ax.text(np.sqrt(high * curve["amount"].max()), top - 0.03, "mimo data\nučení", ha="center",
            va="top", fontsize=9, color="#6b6b67")
    ax.plot(curve["amount"], curve["risk"], color=COLORS["champion"], lw=2,
            label="riziko podle championa (průměr 2 000 úvěrů)")
    ax.plot(bins["median_amount"], bins["actual"], "o", color=INK, ms=7,
            label="skutečný podíl odepsaných 2007–08")
    end = curve.iloc[-1]
    ax.annotate(f"{thousands(end['amount'])} USD: {end['risk']:.0%}",
                (end["amount"], end["risk"]), textcoords="offset points", xytext=(-10, -22),
                ha="right", fontsize=9, color=COLORS["champion"])
    ax.set_xscale("log")
    ax.set_ylim(0, top)
    ax.set_xlabel("schválená částka (USD, logaritmická osa)")
    ax.set_ylabel("riziko odepsání")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: thousands(v)))
    ax.set_title("Co champion predikuje podél částky (data učení: 5 tis. – 1,4 mil. USD)")
    ax.grid(color="#e6e6e2")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_stress(curve: pd.DataFrame, points: dict, marks: dict, path) -> None:
    """Očekávaný zisk na žádost podle toho, jak vysoké je skutečné riziko."""
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.axhline(0, color="#9a9a96", lw=1)
    for rule in RULES:
        ax.plot(curve["mean_risk"], curve[rule] / 1000, color=RULE_COLORS[rule], lw=2, label=rule)
        at = points[rule]["mean_risk_at_break"]
        if np.isfinite(points[rule]["delta_star"]) and curve["mean_risk"].min() <= at <= curve["mean_risk"].max():
            ax.plot(at, 0, "o", color=RULE_COLORS[rule], mec="white", mew=2, ms=9, zorder=3)
    for label, x in marks.items():
        ax.axvline(x, color=INK, lw=1, ls="--")
        ax.text(x, ax.get_ylim()[0], f" {label} ({x:.0%})", rotation=90, va="bottom", ha="right",
                fontsize=8, color=INK)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("průměrné skutečné riziko úvěrů 2007–08 (model říká 25 %)")
    ax.set_ylabel("očekávaný zisk na žádost (tis. USD)")
    ax.set_title("Reverse stress test: kdy přestane pravidlo vydělávat (marže 10 %)")
    ax.grid(color="#e6e6e2")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    from sba_risk.data import CLEAN_PATH
    from sba_risk.features import add_features, split_by_year

    if not PREDICTIONS_PATH.exists():
        raise SystemExit("Nejdřív spusť backtest: uv run python -m sba_risk.backtest")
    info = json.loads(INFO_PATH.read_text())
    lgd = info["loss_given_default"]
    df = add_features(pd.read_parquet(CLEAN_PATH))
    parts = split_by_year(df)
    past = pd.concat([parts["train"], parts["valid"]])
    test = test_loans(df)
    pred = pd.read_parquet(PREDICTIONS_PATH)

    # 1. Kde končí data
    ranges = info["input_ranges"]
    inputs = input_table(past, test, ranges)
    inputs.to_csv(INPUTS_PATH, index=False)
    print("Vstupy: rozsah učení, úvěry 2007–08 mimo něj, PSI:")
    print(inputs.round(3).to_string(index=False))

    champion = load_candidates()["champion"]
    low, high = ranges["numeric"]["gr_appv"]
    sample = test.sample(2_000, random_state=SEED)
    amounts = np.geomspace(2_000, OUTSIDE_AMOUNT, 60)
    curve = amount_curve(champion["model"], champion["shift"], sample, amounts)
    bins = amount_bins(pred, high)
    curve.to_csv(AMOUNT_PATH, index=False)
    bins.to_csv(AMOUNT_BINS_PATH, index=False)
    at = lambda a: float(np.interp(np.log(a), np.log(curve["amount"]), curve["risk"]))  # noqa: E731
    outside = {"amount": OUTSIDE_AMOUNT, "risk": at(OUTSIDE_AMOUNT), "risk_at_edge": at(high),
               "risk_at_median": at(float(past["gr_appv"].median())),
               "max_test_amount": float(test["gr_appv"].max()),
               "test_loans_above": int((test["gr_appv"] > high).sum())}
    print(f"\nČástka mimo data: {outside}")
    print(bins.round(3).to_string(index=False))

    # 2. Reverse stress test a scénář
    intervals = json.loads(INTERVALS_PATH.read_text())["intervals"]
    _, careful_high = bounds(pred["risk_champion"], intervals["80"])
    approvals = rule_approvals(pred, careful_high, lgd)
    is_2007 = (pred["year"] == TEST_YEARS[0]).to_numpy()
    actual_2007 = float(pred.loc[is_2007, TARGET].mean())
    share_2007 = float(pd.read_csv("reports/assure/completeness.csv")
                       .set_index("fiscal_year").loc[TEST_YEARS[0], "share"])
    delta_2007 = matching_shift(pred.loc[is_2007, "risk_champion"], actual_2007)
    delta_mild = matching_shift(pred.loc[is_2007, "risk_champion"], actual_2007 * share_2007)
    lgd_crisis = loss_given_default(pred)
    points = break_points(pred, approvals, lgd)
    points_crisis_lgd = break_points(pred, approvals, lgd_crisis)  # i ztráta jako v krizi
    curve_stress = stress(pred, approvals, lgd, np.linspace(-0.2, 2.0, 89))
    curve_stress.to_csv(STRESS_PATH, index=False)
    crisis = scenario(pred, approvals, delta_2007, lgd_crisis)
    mild = scenario(pred, approvals, delta_mild, lgd_crisis)
    baseline = scenario(pred, approvals, 0.0, lgd)
    realized = {rule: float((realized_profit(pred, MAIN_MARGIN) * ok).mean())
                for rule, ok in approvals.items()}
    print(f"\nδ 2007 = {delta_2007:.3f} (mírná verze {delta_mild:.3f}), LGD 2007–08 = {lgd_crisis:.3f}")
    print(f"Body zlomu: {points}")
    print(f"Body zlomu při LGD 2007–08: {points_crisis_lgd}")
    print(f"Výchozí stav (model má pravdu): {baseline}")
    print(f"Scénář rok 2007 znovu: {crisis}")
    print(f"Mírná verze: {mild}")
    print(f"Skutečný zisk 2007–08 na žádost: {realized}")

    register = register_s1_s3(inputs, points, delta_2007, crisis)
    for test_id, r in register.items():
        print(f"{test_id}: {r['light']:9} {r['statistic']}: {r['value']}")
    RESULTS_PATH.write_text(json.dumps(
        {"register": register, "outside_amount": outside, "lgd_train": lgd, "lgd_2007_08": lgd_crisis,
         "delta_2007": delta_2007, "delta_2007_mild": delta_mild, "break_points": points,
         "break_points_lgd_2007_08": points_crisis_lgd,
         "scenarios": {"výchozí": baseline, "rok 2007 znovu": crisis, "mírná verze": mild},
         "realized_2007_08": realized}, indent=2, ensure_ascii=False, default=float) + "\n")

    FIGURES.mkdir(parents=True, exist_ok=True)
    plot_amount(curve, bins, low, high, AMOUNT_FIGURE)
    risk = pred["risk_champion"].to_numpy()
    marks = {"model": float(risk.mean()),
             "krize jako 2007": float(expit(logit(risk) + delta_2007).mean())}
    plot_stress(curve_stress, points, marks, STRESS_FIGURE)
    print(f"\nUloženo: {INPUTS_PATH}, {AMOUNT_PATH}, {AMOUNT_BINS_PATH}, {STRESS_PATH}, "
          f"{RESULTS_PATH}, {AMOUNT_FIGURE}, {STRESS_FIGURE}")


if __name__ == "__main__":
    main()
