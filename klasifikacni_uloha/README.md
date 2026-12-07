# Klasifikace – pitnost vody (Water Potability)

Data set: [Kaggle – Water Potability](https://www.kaggle.com/datasets/adityakadiwal/water-potability)
(`data/water_potability.csv`, 3 276 vzorků vody).
Úloha: podle 9 chemických měření rozhodnout, jestli je voda **pitná (1)**, nebo **nepitná (0)**.

Spuštění:

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python train.py
```

Skript vytvoří `vysledky.json` (všechna čísla níže), `model.joblib` (natrénovaný náhodný les)
a grafy ve složce `grafy/`. Výsledky jsou díky `random_state=42` pokaždé stejné.

## 1. Analýza dat

| atribut | význam | chybí |
|---|---|---|
| ph | kyselost vody (0–14) | 491 |
| Hardness | tvrdost (Ca, Mg), mg/l | 0 |
| Solids | rozpuštěné látky, ppm | 0 |
| Chloramines | chloraminy, ppm | 0 |
| Sulfate | sírany, mg/l | 781 |
| Conductivity | vodivost, μS/cm | 0 |
| Organic_carbon | organický uhlík, ppm | 0 |
| Trihalomethanes | trihalomethany, μg/l | 162 |
| Turbidity | zákal, NTU | 0 |

- **Všechny atributy jsou číselné** (float) → kategorická data nejsou, kódování (OneHotEncoder) není potřeba.
- **Chybějící hodnoty** jsou ve 3 sloupcích, celkem v 1 265 řádcích (39 %). Mazat je by znamenalo
  přijít o velkou část dat, proto je doplňujeme **mediánem** (`SimpleImputer`) **uvnitř pipeline**.
- **Zastoupení tříd:** 1 998 nepitných (61 %) vs. 1 278 pitných (39 %) → mírně nevyvážené.

  ![Zastoupení tříd](grafy/1_zastoupeni_trid.png)

- **Atributy samy o sobě třídy téměř nerozlišují:** korelace s cílem jsou všechny pod |0,035|
  a průměry obou tříd jsou skoro stejné.

  ![Rozdělení atributů podle třídy](grafy/2_rozdeleni_atributu.png)


  Třídy se ale liší **šířkou rozdělení** (směrodatnou odchylkou):

  | atribut | sm. odch. nepitná | sm. odch. pitná |
  |---|---|---|
  | Sulfate | 36,8 | 47,7 |
  | ph | 1,68 | 1,45 |
  | Hardness | 31,1 | 35,6 |
  | Chloramines | 1,50 | 1,70 |

  Tedy např. pitné vzorky mají sírany „rozházenější“ na obě strany, pH zase víc kolem středu.
  Tohle je **nelineární** vztah – lineární model ho nezachytí, rozhodovací stromy ano (to se potvrdí níže).


## 2. Rozdělení dat a pipeline

- `train_test_split` **80 : 20, stratifikovaně** (v obou částech 39 % pitných): 2 620 trénovacích, 656 testovacích.
- Pipeline (`sklearn.pipeline.Pipeline`):
  - **logistická regrese:** `SimpleImputer(median)` → `StandardScaler` → `LogisticRegression(class_weight="balanced")`
  - **náhodný les:** `SimpleImputer(median)` → `RandomForestClassifier(class_weight="balanced")`
    (stromy škálování nepotřebují)
  - **baseline:** `DummyClassifier` – vždy tipne nejčastější třídu; slouží jako „nulová laťka“.
- `class_weight="balanced"` kompenzuje nevyváženost tříd (chyby na menší třídě váží víc).
- Hyperparametry lesa (`max_depth`, `min_samples_leaf`, `max_features`) laděny `GridSearchCV`
  s 5násobnou křížovou validací **jen na trénovacích datech**; nejlepší: `max_depth=None`,
  `min_samples_leaf=1`, `max_features="sqrt"`, 300 stromů.

## 3. Volba metrik

| metrika | proč |
|---|---|
| **accuracy** | základní, ale **zavádějící**: baseline, který vždy řekne „nepitná“, má 61 % |
| **balanced accuracy** | průměr recallu obou tříd – férová při nevyvážených třídách (náhoda = 0,5) |
| **precision (pitná)** | když model řekne „pitná“, jak často má pravdu – **nejdůležitější z pohledu zdraví**: falešně „pitná“ voda (FP) je nebezpečná |
| **recall (pitná)** | kolik skutečně pitných vzorků model najde |
| **F1 (pitná)** | kompromis precision a recall |
| **ROC AUC** | kvalita pravděpodobností nezávisle na prahu 0,5 (0,5 = náhoda, 1 = perfektní) |
| **matice záměn** | ukazuje konkrétní počty TN/FP/FN/TP |

Pozitivní třída = „pitná“ (1).

## 4. Výsledky (testovací data, 656 vzorků)

| model | accuracy | balanced acc. | precision | recall | F1 | ROC AUC |
|---|---|---|---|---|---|---|
| baseline | 0,610 | 0,500 | 0,000 | 0,000 | 0,000 | 0,500 |
| logistická regrese | 0,524 | 0,526 | 0,415 | 0,531 | 0,466 | 0,547 |
| **náhodný les** | **0,649** | **0,608** | **0,569** | 0,418 | **0,482** | **0,660** |


Matice záměn:

![Matice záměn](grafy/4_matice_zamen.png)

| | TN | FP | FN | TP |
|---|---|---|---|---|
| logistická regrese | 208 | 192 | 120 | 136 |
| náhodný les | 319 | 81 | 149 | 107 |

5násobná křížová validace na trénovacích datech (průměr ± sm. odchylka) – ověřuje,
že výsledek není náhoda jednoho rozdělení:

| model | accuracy | balanced acc. | ROC AUC |
|---|---|---|---|
| logistická regrese | 0,495 ± 0,016 | 0,489 ± 0,019 | 0,477 ± 0,018 |
| náhodný les | 0,669 ± 0,016 | 0,638 ± 0,019 | 0,696 ± 0,013 |

Důležitost atributů náhodného lesa – permutační (o kolik klesne ROC AUC, když atribut zamíchám),
**Sulfate 0,099, ph 0,081**, Hardness 0,044, Chloramines 0,043,
Solids 0,039; ostatní ≈ 0 (model je nevyužívá).

![Důležitost atributů](grafy/6_dulezitost_atributu.png)

## 5. Závěry

1. **Logistická regrese na tomto data setu nefunguje** – ROC AUC 0,55 na testu a 0,48 v křížové
   validaci je na úrovni náhody. Koeficienty jsou všechny blízko 0 (max. 0,06). Důvod: model hledá
   *lineární* hranici (průměr třídy posunutý jedním směrem), ale průměry tříd jsou stejné.
2. **Náhodný les je jednoznačně lepší** (ROC AUC 0,66 test / 0,70 CV, balanced accuracy 0,61 / 0,64).
   Stromy umí pravidla typu „Sulfate < 280 **nebo** > 390“, takže zachytí rozdíl v *rozptylu* tříd.
   Nejvíc mu pomáhají přesně ty atributy, kde se rozptyl tříd liší nejvíc (Sulfate, ph).
3. **Přeučení:** les má na trénovacích datech 100 % (stromy si data „zapamatují“), na testu 65 %.
   Ladění ukázalo, že omezení hloubky výsledek na validaci nezlepšilo – rozdíl je dán hlavně tím, že
   data obsahují málo informace, ne špatným nastavením.
4. **Celková kvalita je omezená** – i nejlepší model je jen mírně lepší než náhoda. Atributy jsou
   s cílem velmi slabě svázané (data set je pravděpodobně syntetický). Pro reálné rozhodování
   o pitnosti vody by model **nebyl dostatečně spolehlivý**: z 188 vzorků, které les označil jako
   pitné, je 81 (43 %) ve skutečnosti nepitných.
5. Accuracy samotná by klamala: baseline má 61 %, logistická regrese jen 52 % – proto hodnotíme
   hlavně balanced accuracy, precision a ROC AUC.

## Soubory

| soubor | obsah |
|---|---|
| `train.py` | celý kód: analýza, pipeline, trénink, vyhodnocení, grafy |
| `data/water_potability.csv` | data set |
| `vysledky.json` | všechna naměřená čísla (analýza, CV, test, koeficienty, důležitosti) |
| `model.joblib` | natrénovaná pipeline s náhodným lesem (`joblib.load(...).predict(df)`) |
| `grafy/` | grafy 1–7 (třídy, rozdělení, korelace, matice záměn, ROC, důležitost, pH × Sulfate) |
| `requirements.txt` | verze knihoven |
