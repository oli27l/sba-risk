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

---

# Part II: Nejistota (doplněno 8. 12. 2026, před výpočtem)

Plán je opět sepsaný **dřív** než výsledky a commitnutý samostatně. Kandidáti a testovací úvěry
jsou stejní jako v Part I. Na nejistotu se ptám u **championa**.

## 6. Jaký interval a co pokrývá

- **Postup:** stejný jako 80% interval z Develop (`uncertainty.py`). Bootstrap po bankách (20×) se
  sečte s chybou modelu o 1–3 roky dopředu. Obojí je jen z let 1990–2003.
- **90% interval:** 5. a 95. percentil **stejných** odchylek. Spočítá se a uloží do
  `assure/frozen/intervals.json` dřív, než se podívám na pokrytí na testu. Přepočítaný 80% interval
  musí vyjít stejně jako zmrazený (kontrola, že postup je opravdu stejný).
- **Co interval pokrývá:** pravděpodobnost odepsání **skupiny podobných úvěrů** v roce, kdy byly
  schválené. Jde tedy o průměr, ne o výsledek jednoho úvěru (ten je jen 0, nebo 1). Interval
  zahrnuje i to, jak se riziko mění mezi roky. Je to proto předpovědní interval pro podíl
  odepsaných v budoucím roce, ne jen interval spolehlivosti průměru z minulosti.

**Co už vím z Part I (přiznávám předem):**
- champion riziko na 2007–08 podceňuje: bias −18,6 p. b. v roce 2007 a −13,2 p. b. v roce 2008 (T5 🔴);
- AUC na celém testu je 0,665.

Pokrytí proto čekám spíš nízké. Nová jsou čísla: 90% interval, pokrytí, test poklesu AUC, šedá zóna a shoda modelů.

## 7. Registr testů Part II

| ID | Otázka | Statistika | 🟢 zelená | 🟠 oranžová | 🔴 červená | Akce při 🟠 / 🔴 |
|---|---|---|---|---|---|---|
| **U1** | Pokrývá 90% interval skutečnost? | podíl buněk rok × decil predikce (20 buněk), ve kterých skutečný podíl odepsaných leží v 90% intervalu | ≥ 80 % | 60–80 % | < 60 % | 🟠 uvést, že interval je užší, než tvrdí; 🔴 interval nepodávat jako 90% jistotu, v Develop ho stavět i z krizových let |
| **U2** | Zhoršilo se řazení oproti Develop? (test AUC podle ECB) | S = (AUC_Develop − AUC_test) / SE, jednostranně; AUC_Develop = 0,681 (test 2004–06), SE z bootstrapu po bankách | p ≥ 0,05 | p < 0,05 a pokles < 0,05 | p < 0,05 a pokles ≥ 0,05 | 🟠 sledovat po rocích; 🔴 zpět do Develop |
| **U3** | Kolik rozhodnutí je nejistých? (šedá zóna) | podíl úvěrů, jejichž 90% interval obsahuje práh `break_even` (marže 10 %) | < 20 % | 20–40 % | > 40 % | 🟠 / 🔴 úvěry v šedé zóně posuzuje člověk; v reportu uvést kolik jich je |
| **U4** | Záleží rozhodnutí na volbě modelu? | podíl úvěrů, u kterých champion a challenger rozhodnou jinak (marže 10 %) | < 10 % | 10–25 % | > 25 % | 🟠 / 🔴 uvést jako nejistotu modelu; o volbě modelu rozhoduje T3 (zisk) |

**Proč tyto hranice:**
- **U1:** když je interval správný, padne do něj 90 % buněk. Při 20 buňkách může náhodou vyjít i 80 %
  (asi 1,5 směrodatné odchylky). Pod 60 % už nejde o náhodu.
- **U2:** pokles do 0,05 je malý proti náskoku championa před benchmarkem (asi 0,13 AUC). Test ECB
  porovnává AUC s hodnotou z první validace a hodnotí se p-hodnotou.
- **U3:** kdyby člověk musel posoudit víc než 40 % úvěrů, model mu moc práce neušetří.
- **U4:** rozdíl do 10 % úvěrů je malý. Nad 25 % rozhodnutí silně závisí na tom, jaký model zvolíme.

**Doplňková čísla bez semaforu:**
- pokrytí 80% intervalu, pro srovnání s Develop (tam 83 % buněk na 2004–06);
- **dolní odhad skutečnosti:** kdyby chybějící (v roce 2014 ještě běžící) úvěry všechny splatily,
  byl by podíl odepsaných = pozorovaný podíl × část úvěrů, která je v datech (72 % pro 2007, 57 % pro 2008);
- **DeLongův test** rozdílu AUC champion − challenger na stejných úvěrech. K němu srovnání chyby AUC
  z DeLongova vzorce (předpokládá nezávislé úvěry) a z bootstrapu po bankách;
- **opatrné pravidlo** (rezerva na nejistotu, *margin of conservatism*): schválit, jen když je pod
  prahem i horní hranice 80% intervalu. Uvede se jeho zisk proti běžnému pravidlu.

## 8. Rozhodnutí podle výsledků Part II (stanoveno předem)

| Výsledek | Rozhodnutí |
|---|---|
| U2 🔴 | **zpět do Develop** |
| U1 🔴 | champion zůstává, interval se ale v reportu i v balíčku nesmí podávat jako 90% jistota (limit + úkol pro Develop) |
| U3 nebo U4 🟠 / 🔴 | champion zůstává; úvěry v šedé zóně posuzuje člověk, uvést v limitech |
| jinak | **champion zůstává**, interval platí |

---

# Part III: Stres (doplněno 8. 12. 2026, před výpočtem)

Ptám se, **kde champion přestává být důvěryhodný**. Kandidát, úvěry 2007–08, LGD 0,620 a marže
10 % jsou stejné jako v Part I a II.

## 9. Kde končí data

- **Rozsah učení:** 0,5. až 99,5. percentil let 1990–2003 pro číselné vstupy a seznam viděných
  kategorií. Rozsahy jsou uložené v `model_info.json` a balíček podle nich varuje. Pro každý vstup
  uvedu, jaká část úvěrů 2007–08 leží mimo.
- **Případ mimo data:** úvěr **5 mil. USD**. Od roku 2010 je to legální strop programu 7(a), ale
  model se učil jen do 1,4 mil. USD. Ukážu, co champion predikuje podél částky (průměr přes 2 000
  úvěrů z let 2007–08, ostatní údaje beze změny), a porovnám to se skutečností u úvěrů 2007–08
  nad hranicí učení.
- **Žadatelé, které banka zamítla:** v datech nejsou vůbec. Rozeberu to jen slovně, čísla k tomu nemám.

## 10. Registr stresových testů

**Scénář „rok 2007 znovu“:** δ_2007 je posun v logitu, při kterém se průměrné riziko championa
na úvěrech 2007 rovná skutečnému podílu odepsaných (44,6 %). LGD se změří na odepsaných úvěrech
2007–08. Jako mírnější verzi uvedu δ pro dolní odhad skutečnosti (32,0 %, kdyby všechny chybějící
úvěry splatily).

| ID | Otázka | Statistika | 🟢 zelená | 🟠 oranžová | 🔴 červená | Akce při 🟠 / 🔴 |
|---|---|---|---|---|---|---|
| **S1** | Posunul se svět? | PSI každého vstupu: roky 1990–2003 proti 2007–08; počet vstupů s PSI > 0,25 | žádný | 1–2 | ≥ 3 | 🟠 sledovat tyto vstupy; 🔴 v Develop přeučit na novějších letech a PSI hlídat čtvrtletně |
| **S2** | Jak velká krize rozbije pravidlo? (reverse stress test) | δ* = posun skutečného rizika v logitu (pro všechny úvěry stejný), při kterém je očekávaný zisk schválených úvěrů 0 (LGD 0,620) | δ* ≥ 1,5 · δ_2007 | δ_2007 ≤ δ* < 1,5 · δ_2007 | δ* < δ_2007 | 🟠 v recesi přejít na opatrné pravidlo; 🔴 pravidlo v recesi nesmí rozhodovat samo |
| **S3** | Co udělá pravidlo, když se rok 2007 zopakuje? (pesimistický scénář) | očekávaný zisk na úvěr při δ_2007 a LGD z let 2007–08: běžné pravidlo vs. schválit vše | zisk > 0 | zisk ≤ 0, ale víc než schválit vše | zisk ≤ schválit vše | 🟠 / 🔴 při spuštění recese přejít na opatrné pravidlo nebo rozhoduje člověk |

**Proč tyto hranice:**
- **S1:** pro PSI je běžné pravidlo z bankovní praxe: < 0,1 stabilní, 0,1–0,25 střední posun, > 0,25 velký posun.
- **S2:** pravidlo by mělo přežít krizi velkou jako rok 2007 i s rezervou. Rezervu 1,5× volím jako
  úsudek: rok 2007 nebyl nejhorší možný.
- **S3:** pravidlo v krizi nemusí vydělávat, ale nesmí být horší, než kdyby banka schvalovala všechno.

**Doplňkově bez semaforu:**
- δ* opatrného pravidla (horní hranice 80% intervalu) a pravidla „schválit vše“;
- o kolik by muselo vzrůst LGD, aby zisk schválených úvěrů klesl na 0.

## 11. Rozhodnutí podle výsledků Part III (stanoveno předem)

| Výsledek | Rozhodnutí |
|---|---|
| S2 nebo S3 🔴 | champion zůstává, ale v recesi **nesmí rozhodovat sám**. Spouštěč: když podíl odepsaných nového ročníku překročí predikci, přechází se na opatrné pravidlo a rozhoduje člověk. |
| S1 🔴 | úkol pro Develop: přeučit na novějších letech; v provozu sledovat PSI |
| jinak | champion zůstává |

Na konci reportu uvedu **2–3 známé limity**, u každého důkaz a co dělat, když nastane.
