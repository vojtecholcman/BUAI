"""Predikce počtu výpůjček kol za hodinu (gradient boosting, Poissonova ztráta).

Použití:
    python train.py                       natrénuje model a uloží výsledky
    python train.py --validace data.csv   navíc vyhodnotí model na zadaném CSV

Vyhodnocení probíhá dvěma způsoby:
    nahodne_rozdeleni  stejné rozdělení jako referenční sešit (srovnání s MAE 25)
    casove_rozdeleni   trénink na minulosti, test na posledních 20 % času;
                       odpovídá skutečnému použití, predikci dopředu

Uložený model se používá s korekcí úrovně poptávky (viz level_factors).
"""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "data" / "vypujcky_kol.csv"
MODEL_PATH = ROOT / "model.joblib"
RESULTS_PATH = ROOT / "vysledky.json"

BASE_FEATURES = [
    "rocni_obdobi",
    "rok",
    "mesic",
    "hodina",
    "svatek",
    "den_v_tydnu",
    "pracovni_den",
    "pocasi",
    "teplota",
    "pocitova_teplota",
    "vlhkost",
    "vitr",
]
RANDOM_SPLIT_FEATURES = BASE_FEATURES + ["den_index"]
# Rok model pro budoucnost nepomáhá: stromy neumí extrapolovat růst poptávky.
FORWARD_FEATURES = [name for name in BASE_FEATURES if name != "rok"]
TARGET = "pocet"

REFERENCE_TEST_SIZE = 0.2
REFERENCE_RANDOM_STATE = 1  # stejné rozdělení jako referenční sešit
TIME_TEST_SIZE = 0.2
RANDOM_STATE = 42
FIRST_DAY = pd.Timestamp("2011-01-01")

CALIBRATION_DAYS = 7
CALIBRATION_ITERATIONS = 3


def load_data(path):
    data = pd.read_csv(path, parse_dates=["den"])
    data = data.sort_values(["den", "hodina"]).reset_index(drop=True)
    data["den_index"] = (data["den"] - FIRST_DAY).dt.days
    return data


def new_booster():
    return HistGradientBoostingRegressor(
        loss="poisson",
        max_iter=600,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        random_state=RANDOM_STATE,
    )


def new_reference_forest():
    return RandomForestRegressor(
        n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1
    )


def evaluate(y, predictions):
    return {
        "MAE": float(mean_absolute_error(y, predictions)),
        "MSE": float(mean_squared_error(y, predictions)),
        "RMSE": float(root_mean_squared_error(y, predictions)),
    }


def level_factors(history, history_predictions, days):
    """Poměr skutečných a predikovaných výpůjček za předchozí dny.

    Pro každý den z `days` bere jen dny před ním, takže do korekce nevstupuje
    budoucnost. Po konci historie zůstává poslední známý poměr.
    """
    daily = (
        history.assign(predikce=history_predictions)
        .groupby("den")[[TARGET, "predikce"]]
        .sum()
    )
    last_day = max(daily.index.max(), days.max())
    calendar = pd.date_range(daily.index.min(), last_day, freq="D")
    recent = (
        daily.reindex(calendar)
        .rolling(CALIBRATION_DAYS, min_periods=3)
        .sum()
        .shift(1)
    )
    factors = (recent[TARGET] / recent["predikce"]).ffill().clip(0.3, 3.0)
    return days.map(factors).fillna(1.0)


def fit_forward_model(train):
    """Natrénuje model tvaru poptávky očištěný o její aktuální úroveň."""
    factors = pd.Series(1.0, index=train.index)
    for _ in range(CALIBRATION_ITERATIONS):
        model = new_booster().fit(
            train[FORWARD_FEATURES],
            train[TARGET] / factors,
            sample_weight=factors,
        )
        factors = level_factors(
            train, model.predict(train[FORWARD_FEATURES]), train["den"]
        )
    return model


def predict_forward(model, history, rows):
    """Predikuje `rows`; korekce vychází ze skutečností v `history`."""
    factors = level_factors(
        history, model.predict(history[FORWARD_FEATURES]), rows["den"]
    )
    return model.predict(rows[FORWARD_FEATURES]) * factors.to_numpy()


def random_split_report(data):
    train, test = train_test_split(
        data,
        test_size=REFERENCE_TEST_SIZE,
        random_state=REFERENCE_RANDOM_STATE,
    )
    forest = new_reference_forest().fit(train[BASE_FEATURES], train[TARGET])
    booster = new_booster().fit(train[RANDOM_SPLIT_FEATURES], train[TARGET])
    return {
        "pocet_trenovacich": len(train),
        "pocet_testovacich": len(test),
        "referencni_nahodny_les": {
            "testovaci": evaluate(test[TARGET], forest.predict(test[BASE_FEATURES]))
        },
        "novy_model": {
            "trenovaci": evaluate(
                train[TARGET], booster.predict(train[RANDOM_SPLIT_FEATURES])
            ),
            "testovaci": evaluate(
                test[TARGET], booster.predict(test[RANDOM_SPLIT_FEATURES])
            ),
        },
    }


def time_split_report(data):
    cut = int(len(data) * (1 - TIME_TEST_SIZE))
    train, test = data.iloc[:cut], data.iloc[cut:]

    forest = new_reference_forest().fit(train[BASE_FEATURES], train[TARGET])
    model = fit_forward_model(train)

    report = {
        "pocet_trenovacich": len(train),
        "pocet_testovacich": len(test),
        "test_od": str(test["den"].iloc[0].date()),
        "prumer_vypujcek_v_testu": float(test[TARGET].mean()),
        "referencni_nahodny_les": {
            "testovaci": evaluate(test[TARGET], forest.predict(test[BASE_FEATURES]))
        },
        "novy_model": {
            "trenovaci": evaluate(
                train[TARGET], predict_forward(model, train, train)
            ),
            "testovaci": evaluate(test[TARGET], predict_forward(model, data, test)),
        },
    }
    return model, report


def validate(model, history, path):
    """Vypíše predikce pro CSV; metriky spočítá, pokud je vyplněný počet."""
    rows = pd.read_csv(path, parse_dates=["den"]).dropna(
        subset=["den"] + FORWARD_FEATURES
    )
    if rows.empty:
        raise SystemExit(f"{path}: soubor neobsahuje žádné vyplněné řádky")

    predictions = predict_forward(model, history, rows)
    output = rows.copy()
    output["predikce"] = predictions.round(1)
    print("\nValidace:")
    print(output.to_string(index=False))

    if TARGET in rows and rows[TARGET].notna().all():
        metrics = evaluate(rows[TARGET], predictions)
        print(
            f"MAE: {metrics['MAE']:.4f}  MSE: {metrics['MSE']:.4f}  "
            f"RMSE: {metrics['RMSE']:.4f}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--validace", type=Path, help="CSV se sloupci datasetu")
    args = parser.parse_args()

    data = load_data(DATASET)
    model, time_report = time_split_report(data)
    joblib.dump(model, MODEL_PATH)

    results = {
        "nahodne_rozdeleni": random_split_report(data),
        "casove_rozdeleni": time_report,
    }
    RESULTS_PATH.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(results, indent=2, ensure_ascii=False))

    if args.validace:
        validate(model, data, args.validace)


if __name__ == "__main__":
    main()
