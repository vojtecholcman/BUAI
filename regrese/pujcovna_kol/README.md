# Půjčovna kol

## Zadání úkolu

9.11. Regrese procvičování

Pro půjčovnu kol ve Washingtonu dodat model predikce počtu kol za hodinu, pro které si přijdou zákazníci, aby půjčovna mohla dopředu připravit potřebný počet kol. [Modelové řešení](https://colab.research.google.com/github/mlcollege/ai-academy/blob/main/06-Regrese/Vypujcky_kol_reseni.ipynb) má průměrnou absolutní chybu 25 kol za hodinu; úkolem je model vylepšit tak, aby byl pro půjčovnu použitelný.

[Dataset](https://raw.githubusercontent.com/mlcollege/ai-academy/main/06-Regrese/data/vypujcky_kol.csv)

## Spuštění

Projekt používá sdílený venv `../.venv`:

```
../.venv/bin/pip install -r requirements.txt
../.venv/bin/python train.py [--validace data.csv]
```

Skript uloží `model.joblib` a `vysledky.json`.

## Model

Gradient boosting (`HistGradientBoostingRegressor`) s Poissonovou ztrátou, porovnaný s náhodným lesem ze sešitu na dvou rozděleních dat:

- **Náhodné rozdělení** je stejné jako v sešitu (80:20, `random_state=1`). Slouží ke srovnání s MAE 25. Nový model tu navíc používá pořadové číslo dne.
- **Časové rozdělení** trénuje na prvních 80 % času a testuje od 2012-08-07. Odpovídá skutečnému použití, tedy predikci dopředu. Nový model tu nepoužívá rok; predikci násobí poměrem skutečných a predikovaných výpůjček za předchozích 7 dní, aby zachytil růst poptávky.

## Výsledky na testovacích datech

| Rozdělení | Model | MAE | MSE | RMSE |
|---|---|---:|---:|---:|
| náhodné | náhodný les ze sešitu | 25,39 | 1807,52 | 42,51 |
| náhodné | nový model | 21,68 | 1258,95 | 35,48 |
| časové | náhodný les ze sešitu | 44,99 | 4838,22 | 69,56 |
| časové | nový model | 35,18 | 3182,19 | 56,41 |

Průměr výpůjček v časovém testu je 248,75 kola za hodinu. Pro predikci dopředu je směrodatný řádek časového rozdělení.

## Omezení

- Metriky používají skutečné, ne předpovídané počasí; s předpovědí bude chyba vyšší.
- Korekce úrovně předpokládá, že jsou známé skutečné výpůjčky do předchozího dne.
- Uložený model je natrénovaný jen na prvních 80 % času.
