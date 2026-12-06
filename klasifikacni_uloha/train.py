"""Klasifikace pitnosti vody (Water Potability, Kaggle): logistická regrese vs. náhodný les.

Použití:
    python train.py

Skript:
  1. analyzuje data set (atributy, chybějící hodnoty, zastoupení tříd) a uloží grafy,
  2. rozdělí data na trénovací a testovací (80:20, stratifikovaně),
  3. natrénuje pipeline s logistickou regresí a s náhodným lesem (+ naivní baseline),
  4. vyhodnotí modely metrikami kvality a uloží výsledky, grafy a nejlepší model.
"""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "data" / "water_potability.csv"
FIGURES = ROOT / "grafy"
MODEL_PATH = ROOT / "model.joblib"
RESULTS_PATH = ROOT / "vysledky.json"

TARGET = "Potability"
TEST_SIZE = 0.2
RANDOM_STATE = 42
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
CV_METRICS = ["accuracy", "balanced_accuracy", "f1", "roc_auc"]


# ---------------------------------------------------------------- 1. analýza dat
def analyze(data):
    features = [c for c in data.columns if c != TARGET]
    counts = data[TARGET].value_counts().sort_index()
    analysis = {
        "pocet_radku": len(data),
        "atributy": {c: str(data[c].dtype) for c in features},
        "kategoricke_atributy": [c for c in features if data[c].dtype == object],
        "chybejici_hodnoty": {c: int(n) for c, n in data.isna().sum().items() if n},
        "radky_s_chybejici_hodnotou": int(data.isna().any(axis=1).sum()),
        "zastoupeni_trid": {
            "0_nepitna": int(counts[0]),
            "1_pitna": int(counts[1]),
            "podil_pitne": round(counts[1] / len(data), 4),
        },
        "korelace_s_cilem": data.corr()[TARGET].drop(TARGET).round(4).to_dict(),
        "prumery_podle_tridy": data.groupby(TARGET).mean().T.round(3).to_dict(),
        # průměry se mezi třídami téměř neliší, liší se ale rozptyl (šířka rozdělení)
        "smer_odchylky_podle_tridy": data.groupby(TARGET).std().T.round(3).to_dict(),
    }

    FIGURES.mkdir(exist_ok=True)

    # zastoupení tříd
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(["0 – nepitná", "1 – pitná"], counts.values, color=["#c0504d", "#4f81bd"])
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v} ({v / len(data):.0%})", ha="center", va="bottom")
    ax.set_title("Zastoupení tříd")
    ax.set_ylabel("počet vzorků")
    fig.tight_layout()
    fig.savefig(FIGURES / "1_zastoupeni_trid.png", dpi=120)
    plt.close(fig)

    # rozdělení atributů podle třídy
    fig, axes = plt.subplots(3, 3, figsize=(13, 10))
    for ax, col in zip(axes.flat, features):
        for cls, color in [(0, "#c0504d"), (1, "#4f81bd")]:
            ax.hist(data.loc[data[TARGET] == cls, col].dropna(), bins=40,
                    alpha=0.55, density=True, color=color, label=f"třída {cls}")
        ax.set_title(f"{col} (chybí {data[col].isna().sum()})")
    axes.flat[0].legend()
    fig.suptitle("Rozdělení atributů podle třídy (hustota)")
    fig.tight_layout()
    fig.savefig(FIGURES / "2_rozdeleni_atributu.png", dpi=120)
    plt.close(fig)

    # korelační matice
    corr = data.corr()
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im)
    ax.set_title("Korelační matice")
    fig.tight_layout()
    fig.savefig(FIGURES / "3_korelace.png", dpi=120)
    plt.close(fig)

    return analysis, features


# ---------------------------------------------------------------- 2. pipeline
def build_models():
    """Každý model je pipeline: doplnění chybějících hodnot -> (škálování) -> klasifikátor.

    Imputer je součástí pipeline, takže medián se počítá jen z trénovacích dat
    (v každém foldu křížové validace zvlášť) a nedochází k úniku informace z testu.
    Data set nemá kategorické atributy, proto není potřeba OneHotEncoder.
    """
    baseline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", DummyClassifier(strategy="most_frequent")),
    ])
    logreg = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ])
    forest = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE)),
    ])
    # ladění hyperparametrů náhodného lesa křížovou validací na trénovacích datech
    forest_search = GridSearchCV(
        forest,
        param_grid={
            "model__n_estimators": [300],
            "model__max_depth": [None, 10, 20],
            "model__min_samples_leaf": [1, 3, 5],
            "model__max_features": ["sqrt", 0.5],
        },
        scoring="roc_auc",
        cv=CV,
        n_jobs=-1,
    )
    return {
        "baseline (nejčastější třída)": baseline,
        "logisticka_regrese": logreg,
        "nahodny_les": forest_search,
    }


# ---------------------------------------------------------------- 3. metriky
def test_metrics(y_true, y_pred, y_proba):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "balanced_accuracy": round(balanced_accuracy_score(y_true, y_pred), 4),
        "precision_pitna": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall_pitna": round(recall_score(y_true, y_pred), 4),
        "f1_pitna": round(f1_score(y_true, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_true, y_proba), 4),
        "matice_zamen": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
    }


def main():
    data = pd.read_csv(DATASET)
    analysis, features = analyze(data)
    print("=== Analýza dat ===")
    print(json.dumps(analysis, indent=2, ensure_ascii=False))

    X, y = data[features], data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    results = {
        "analyza": analysis,
        "rozdeleni": {
            "trenovaci": len(X_train),
            "testovaci": len(X_test),
            "podil_pitne_train": round(y_train.mean(), 4),
            "podil_pitne_test": round(y_test.mean(), 4),
        },
        "modely": {},
    }

    fitted = {}
    for name, model in build_models().items():
        print(f"\n=== {name} ===")
        model.fit(X_train, y_train)
        estimator = model.best_estimator_ if hasattr(model, "best_estimator_") else model
        fitted[name] = estimator

        # křížová validace na trénovacích datech (stabilita výsledku, ne jen jedno rozdělení)
        cv = cross_validate(estimator, X_train, y_train, cv=CV, scoring=CV_METRICS, n_jobs=-1)
        cv_summary = {
            m: {"prumer": round(cv[f"test_{m}"].mean(), 4), "smer_odchylka": round(cv[f"test_{m}"].std(), 4)}
            for m in CV_METRICS
        }

        y_pred = estimator.predict(X_test)
        y_proba = estimator.predict_proba(X_test)[:, 1]
        entry = {
            "krizova_validace_train": cv_summary,
            "trenovaci": test_metrics(y_train, estimator.predict(X_train), estimator.predict_proba(X_train)[:, 1]),
            "testovaci": test_metrics(y_test, y_pred, y_proba),
        }
        if hasattr(model, "best_params_"):
            entry["nejlepsi_hyperparametry"] = model.best_params_
        if name == "logisticka_regrese":
            coefs = estimator.named_steps["model"].coef_[0]
            entry["koeficienty_standardizovane"] = {f: round(c, 4) for f, c in zip(features, coefs)}
        results["modely"][name] = entry

        print(classification_report(y_test, y_pred, target_names=["nepitná", "pitná"], zero_division=0))
        print(json.dumps(entry, indent=2, ensure_ascii=False))

    # ---------------------------------------------------------------- grafy výsledků
    compared = {k: v for k, v in fitted.items() if not k.startswith("baseline")}

    fig, axes = plt.subplots(1, len(compared), figsize=(10, 4))
    for ax, (name, est) in zip(axes, compared.items()):
        ConfusionMatrixDisplay.from_estimator(
            est, X_test, y_test, display_labels=["nepitná", "pitná"], ax=ax, colorbar=False
        )
        ax.set_title(name)
    fig.tight_layout()
    fig.savefig(FIGURES / "4_matice_zamen.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, est in compared.items():
        RocCurveDisplay.from_estimator(est, X_test, y_test, ax=ax, name=name)
    ax.plot([0, 1], [0, 1], "k--", label="náhoda (AUC = 0.5)")
    ax.legend()
    ax.set_title("ROC křivka – testovací data")
    fig.tight_layout()
    fig.savefig(FIGURES / "5_roc.png", dpi=120)
    plt.close(fig)

    # důležitost atributů náhodného lesa – permutační (na testovacích datech)
    forest = fitted["nahodny_les"]
    perm = permutation_importance(
        forest, X_test, y_test, scoring="roc_auc", n_repeats=20, random_state=RANDOM_STATE, n_jobs=-1
    )
    importance = pd.Series(perm.importances_mean, index=features).sort_values()
    results["modely"]["nahodny_les"]["permutacni_dulezitost_roc_auc"] = importance[::-1].round(4).to_dict()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(importance.index, importance.values, xerr=perm.importances_std[importance.index.map(features.index)])
    ax.set_title("Náhodný les – permutační důležitost atributů\n(pokles ROC AUC po zamíchání atributu)")
    fig.tight_layout()
    fig.savefig(FIGURES / "6_dulezitost_atributu.png", dpi=120)
    plt.close(fig)

    # vztah pH a Sulfate – ukazuje nelineární hranici, kterou lineární model nezachytí
    fig, ax = plt.subplots(figsize=(7, 5))
    for cls, color in [(0, "#c0504d"), (1, "#4f81bd")]:
        part = data[data[TARGET] == cls]
        ax.scatter(part["ph"], part["Sulfate"], s=6, alpha=0.5, color=color, label=f"třída {cls}")
    ax.set_xlabel("ph")
    ax.set_ylabel("Sulfate")
    ax.legend()
    ax.set_title("pH vs. Sulfate podle třídy")
    fig.tight_layout()
    fig.savefig(FIGURES / "7_ph_sulfate.png", dpi=120)
    plt.close(fig)

    # ---------------------------------------------------------------- uložení
    joblib.dump(forest, MODEL_PATH, compress=3)
    RESULTS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== Souhrn (testovací data) ===")
    summary = pd.DataFrame({k: {m: v for m, v in r["testovaci"].items() if m != "matice_zamen"}
                            for k, r in results["modely"].items()}).T
    print(summary.to_string())
    print(f"\nModel uložen do {MODEL_PATH.name}, výsledky do {RESULTS_PATH.name}, grafy do {FIGURES.name}/")


if __name__ == "__main__":
    main()
