# Test plán – Model Assurance, Part I: Backtesting

Autor a odpovědná osoba (owner) všech testů: Oleh Lysenko. Plán je sepsaný **před** spuštěním
kandidátů na testovacích datech. Důkazem je commit tohoto souboru v gitu: výsledky vzniknou až
v pozdějších commitech.

## 1. Kandidáti (zmrazení)

Všichni tři se učí na **stejných** úvěrech schválených v letech **1990–2003** a po zmrazení se už
nemění.

| Role | Model | Nastavení | Soubor |
|---|---|---|---|
| **Champion** | gradient boosting (`HistGradientBoostingClassifier`) | `learning_rate=0.05`, `max_leaf_nodes=63`, seed 0 | `src/sba_risk/artifacts/model.joblib`, SHA-256 `22546710…39ea96` (release v0.1.0) |
| **Challenger** | logistická regrese (L2) | `C=0.01` (vybráno na validaci v Develop) | `assure/frozen/logit.joblib`, SHA-256 `752df462…32db9f` |
| **Naivní benchmark** | podíl odepsaných v odvětví (`SectorRate`) | – | `assure/frozen/baseline.joblib`, SHA-256 `02e4388d…2d90f2` |

Otisky challengera a benchmarku byly doplněné při zmrazení (krok 14), jak plán ohlašoval.
Hranice testů se nezměnily. Úplné otisky a posuny jsou v `assure/frozen/candidates.json`.

**Jak se kandidáti použijí:** stejně jako v balíčku. Pravděpodobnost z modelu se posune v logit
škále o posun odhadnutý backtestem v čase a bootstrapem po bankách (`uncertainty.py`). Pro
championa je to uložený posun 0,529, pro challengera a benchmark se spočítá stejným postupem
(20 opakování, seed 0). Všechno jen z let 1990–2003, tedy před testem.

## 2. Testovací data

| | |
|---|---|
| **Úvěry** | schválené 1. 1. 2007 – 31. 12. 2008, které jsou v datech ukončené (splaceny nebo odepsány) |
| **Počet** | 97 522 úvěrů (2007: 66 793, 2008: 30 729), 2 150 bank |
| **Jednotky** | riziko = pravděpodobnost odepsání; zisk v USD |
| **Rozhodnutí** | schválit, když riziko < práh `break_even`; marže **10 %** (citlivost 5 % a 20 %), LGD 0,620 z let 1990–2003 |
| **Proč tato data** | Na roky 2004–06 jsem se v Develop díval a kvůli nim jsem změnil model (vyřazení `Term`). Jejich výsledek už není poctivé číslo. Úvěry 2007–08 jsem s modely nikdy nepoužil. |

**Co o testu už vím (přiznávám předem):** podíl odepsaných po letech (2007: 44,6 %, 2008: 36,1 %)
a počty úvěrů. Na predikce žádného modelu na těchto letech jsem se nedíval.

**Známé riziko dat (ověří krok 2):** data končí rokem 2014 a úvěry, které tehdy ještě běžely,
v nich zřejmě chybí. Mezi úvěry 2007–08 tak může být víc odepsaných, než kolik jich bylo ve
skutečnosti. Testy pořadí (AUC) to ovlivní méně než testy úrovně rizika (T5). Proto se
výsledky hlásí zvlášť za rok 2007 a 2008.

## 3. Návrh backtestu

- **Out-of-time:** učení 1990–2003, test 2007–08. Banka by model takto použila na budoucí úvěry.
- **Chyba jako rozdělení:** AUC, Brierovo skóre a log loss celkem, po rocích, po odvětvích
  (s alespoň 1 000 úvěry), po čtvrtinách výše úvěru a pro nové a stávající firmy.
- **Interval ke každé metrice:** bootstrap po bankách (úvěry jedné banky nejsou nezávislé),
  1 000 opakování, seed 0, 95% percentilový interval.
- **Ztráta rozhodnutí:** skutečný zisk banky z úvěrů, které pravidlo schválí (`decision.py`).
- **Prokletí vítěze:** validační AUC championa z Develop (0,621) vedle testového AUC.
- **Test se otevře jednou.** Pokud výsledek povede ke změně modelu, napíšu to. Model se tím vrací
  do Develop a jeho výsledek tu přestává být poctivé číslo.

## 4. Registr testů

| ID | Otázka | Statistika | 🟢 zelená | 🟠 oranžová | 🔴 červená | Akce při 🟠 / 🔴 |
|---|---|---|---|---|---|---|
| **T1** | Je champion lepší než naivní benchmark? | Brier skill score `1 − Brier_champion / Brier_benchmark` | ≥ 10 % | 3–10 % | < 3 % | 🟠 nasadit, malý přínos uvést; 🔴 zpět do Develop |
| **T2** | Řadí champion úvěry podle rizika i v nových letech? | AUC v roce 2007 a 2008 zvlášť (+ 95% interval) | ≥ 0,65 v obou | 0,60–0,65 | < 0,60 v některém roce | 🟠 sledovat po rocích; 🔴 zpět do Develop |
| **T3** | Je champion opravdu lepší než challenger? | rozdíl zisku pravidla (champion − challenger) na stejných úvěrech, párový bootstrap po bankách | p < 0,05 a zisk ≥ 100 USD na úvěr | p < 0,05, menší zisk | p ≥ 0,05 | 🟠 zvážit jednodušší model; 🔴 championem se stává logit |
| **T4** | Vydělá pravidlo championa víc než „schválit vše“? | rozdíl zisku (pravidlo − schválit vše), párový bootstrap po bankách, marže 10 % (a 5 %, 20 %) | p < 0,05 při 10 % a kladný rozdíl u všech tří marží | p < 0,05 jen při 10 % | p ≥ 0,05 nebo záporný rozdíl | 🟠 pravidlo jen při ověřené marži; 🔴 pravidlo nepoužívat, rozhoduje člověk |
| **T5** | Sedí úroveň rizika? | bias = průměrné riziko − skutečný podíl odepsaných, po rocích | \|b\| < 3 p. b. | 3–6 p. b. | > 6 p. b. | 🟠 upozornit uživatele; 🔴 přeučit nebo zvětšit posun, rozšířit interval |
| **T6** | Je některé odvětví předpovídané hůř než ostatní? | relativní bias odvětví (bias odvětví − bias celku), bootstrap test po bankách, Holmova korekce | žádné významné odvětví s \|b\| > 3 p. b. | významné, ale \|b\| ≤ 6 p. b. | významné s \|b\| > 6 p. b. | 🟠 uvést v limitech; 🔴 odvětví posuzuje člověk |
| **T7** | Sedí strmost predikcí? (obdoba Mincer–Zarnowitz) | kalibrační regrese `logit P(y = 1) = a + b · logit(riziko)`, sklon b | b ∈ [0,8; 1,2] | b ∈ [0,6; 0,8) nebo (1,2; 1,4] | jinak | 🟠 upozornit; 🔴 překalibrovat (Platt) |
| **T8** | Pohybuje se riziko správným směrem? | počet zaměstnanců ×2 u každého úvěru (ostatní beze změny); podíl úvěrů, u nichž riziko **vzroste** o víc než 0,5 p. b. | < 10 % | 10–25 % | > 25 % | 🟠 uvést v limitech; 🔴 zpět do Develop |

**Proč tyto hranice:**
- **T1:** v Develop (2004–06) vyšel Brier skill 15 %. Pod 3 % už složitý model nepřináší dost proti jednoduché tabulce.
- **T2:** v Develop vyšlo AUC 0,68 a u benchmarku 0,54.
- **T3:** 100 USD na úvěr je kolem 10 mil. USD na testu. Menší rozdíl nevyváží dražší údržbu a horší vysvětlitelnost boostingu.
- **T8:** očekávám, že větší firma nemá vyšší riziko. Odchylky do 0,5 p. b. jsou šum stromů.

**Mnohonásobné testování:** p-hodnoty T3 a T4 se opravují **Holmovou** metodou jako jedna
rodina (α = 0,05). Testy odvětví v T6 tvoří samostatnou rodinu, opravenou taky Holmem.

## 5. Rozhodnutí podle výsledků (stanoveno předem)

| Výsledek | Rozhodnutí |
|---|---|
| T1 nebo T2 🔴 | **zpět do Develop** |
| T3 🔴 | **championem se stává challenger** (logit) |
| T4 🔴 | model se smí používat jen pro pořadí rizika, ne pro schvalování |
| T5–T8 🔴 | champion zůstává; limit + akce z tabulky (překalibrovat, upozornit, rozhoduje člověk) |
| jinak | **champion zůstává** |
