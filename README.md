# sba-risk

[![tests](https://github.com/oli27l/sba-risk/actions/workflows/tests.yml/badge.svg)](https://github.com/oli27l/sba-risk/actions/workflows/tests.yml)

Odhad rizika, že úvěr s ručením SBA (Small Business Administration) skončí odepsáním,
s 80% intervalem a doporučením schválit / zamítnout podle očekávaného zisku banky.
Pro analytika banky, který posuzuje žádost o úvěr malé firmě.

Seminární práce 4EK481/4EK666 Modelling in Data Science: Part III Production a Model Assurance
(Part I–III, viz [níže](#model-assurance-part-iiii-jak-to-ověřit)).

## Instalace

Potřebuješ Python 3.12 nebo novější.

```bash
pip install "sba-risk @ git+https://github.com/oli27l/sba-risk@v0.1.0"
```

Balíček obsahuje natrénovaný model, data z Kaggle k použití nepotřebuješ.
Ukázka použití: [notebooks/example.ipynb](notebooks/example.ipynb).

### Pro vývoj (znovu spočítat výsledky, spustit testy)

Potřebuješ [uv](https://docs.astral.sh/uv/) (`brew install uv`).

```bash
git clone https://github.com/oli27l/sba-risk.git
cd sba-risk
uv sync
```

Data: viz [data/README.md](data/README.md).

## Použití v Pythonu

```python
from sba_risk import predict_risk

predict_risk({
    "amount": 100_000,      # schválená částka v USD
    "sba_share": 0.75,      # podíl záruky SBA
    "naics": 44,            # kód odvětví (stačí 2 číslice)
    "state": "CA",          # stát firmy
    "bank_state": "CA",     # stát banky
    "employees": 5,
    "new_jobs": 0,
    "retained_jobs": 5,
    "new_business": False,
    "revolving": "N",
})
# {'probability': 0.202, 'risk': 0.300, 'low': 0.183, 'high': 0.472,
#  'break_even': 0.392, 'decision': 'schválit', 'warnings': []}
```

- `probability` – pravděpodobnost odepsání podle modelu,
- `risk`, `low`, `high` – posunutá pravděpodobnost a její 80% interval,
- `decision` – schválit / zamítnout podle očekávaného zisku banky (marže 10 %, lze změnit
  parametrem `margin`).

Popis všech vstupů: `from sba_risk import FIELDS`. Nesmyslný vstup vyvolá `ValueError`,
neobvyklý vstup varování `RiskWarning`.

## Znovu spočítat výsledky

```bash
uv run python -m sba_risk.data   # vyčistí CSV a uloží data/sba_clean.parquet
uv run python -m sba_risk.describe   # otázky 1A a 1B, grafy do reports/figures/
uv run python -m sba_risk.features   # rozdělení na train / valid / test
uv run python -m sba_risk.model      # naučí modely, uloží nejlepší do src/sba_risk/artifacts/
uv run python -m sba_risk.uncertainty   # 80% interval a kontrola pokrytí na testu
uv run python -m sba_risk.decision   # pravidla schvalování a zisk banky na 2004–06
```

## Model Assurance (Part I–III): jak to ověřit

Plán testů je v [assure/TEST_PLAN.md](assure/TEST_PLAN.md): semafory a co dělat při
oranžové a červené. U každé části byl commitnutý dřív než výsledky, pořadí jde ověřit v
`git log`. Kandidáti jsou zmrazení pod tagem `assure-frozen` ve složce `assure/frozen/`,
jejich otisky SHA-256 jsou v `candidates.json`. Poctivý test tvoří úvěry z let 2007–08.

Postup (potřebuješ `data/SBAnational.csv`, viz [data/README.md](data/README.md)):

```bash
uv run python -m sba_risk.data              # vyčistí CSV → data/sba_clean.parquet
uv run python -m sba_risk.backtest          # Part I: backtest T1–T4 (otevře test 2007–08)
uv run python -m sba_risk.sense             # Part I: kontroly smyslu T5–T8
uv run python -m sba_risk.uncertainty_check # Part II: intervaly a nejistota U1–U4
uv run python -m sba_risk.stress            # Part III: rozsah dat, PSI, reverse stress S1–S3
```

Výsledky se zapíšou do `reports/assure/` a grafy 8–12 do `reports/figures/`. Seed je
pevný, takže vyjdou stejná čísla jako v repozitáři (`git status` pak neukáže žádnou
změnu).

| Část | Testy | Výsledky | Kód |
|---|---|---|---|
| I Backtesting | T1–T8 | `backtest.json`, `sense_checks.json` | `backtest.py`, `sense.py` |
| II Nejistota | U1–U4 | `uncertainty_checks.json`, `coverage_cells.csv` | `uncertainty_check.py` |
| III Stres | S1–S3 | `stress.json`, `data_range.csv`, `stress_curve.csv` | `stress.py` |

## Testy

```bash
uv run pytest                    # všech 158 testů (~1,5 min, včetně instalace do nového prostředí)
uv run pytest -m "not slow"      # bez instalace (~20 s)
uv run pytest -m "not slow" --cov=sba_risk   # kolik kódu testy spouštějí (65 %)
```

Testy nepotřebují data z Kaggle (používají vymyšlené úvěry a uložený model).

| Požadavek (Part III) | Jak je ověřený | Soubor |
|---|---|---|
| 1. Stejné odpovědi jako model | 5 uložených úvěrů a jejich predikce (golden); `predict_risk` je vrací s přesností 10⁻¹², i po instalaci do nového prostředí | `test_api.py`, `test_model.py`, `test_production.py` |
| 2. Jen to, co je známo při predikci | uložený model bere přesně povolené proměnné; nic z `LEAKAGE` (odepsání, vyplacení, `Term`); vstupy `predict_risk` je ani nedovolí zadat | `test_features.py`, `test_api.py`, `test_production.py` |
| 3. Špatné vstupy | 17 nesmyslů → `ValueError`; chybějící povinný údaj → chyba; mimo rozsah, rok mimo data, chybějící nepovinný údaj → `RiskWarning` | `test_api.py` |
| 4. Reprodukovatelnost | pevný seed; zamčené verze (`uv.lock`, `scikit-learn==1.9.1`), jiná verze → varování; instalace z balíčku do čistého prostředí | `test_model.py`, `test_uncertainty.py`, `test_production.py` |
| 5. Poctivá nejistota | 80% intervaly pokrývají na testu (2004–06) 83 % skupin; interval jen z bootstrapu by pokryl 13 % | `test_uncertainty.py` |
| 6. Kód od AI je můj kód | každá funkce má testy na malých vymyšlených datech, ve kterých znám správný výsledek; pokrytí kódu 65 % (zbytek jsou skripty `main()` nad skutečnými daty) | `tests/` |
| Ukázka funguje | notebook proběhne od začátku do konce bez chyby | `test_production.py` |
