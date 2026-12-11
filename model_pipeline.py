"""
model_pipeline.py  -  Atelier 2 : Modularisation du code
Projet : Adult Census Income (notebook CRISP-DM)

Fonctions :
    prepare_data()   : charger et prétraiter les données
    train_model()    : entraîner le modèle
    evaluate_model() : évaluer les performances
    save_model()     : sauvegarder le modèle (joblib)
    load_model()     : charger un modèle sauvegardé
    predict()        : prédire avec le modèle sauvegardé
"""

import os
import urllib.request
import subprocess  # nosec B404

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# ======================================================================
# Constantes (décisions prises dans le notebook, Phases 2 et 3)
# ======================================================================
UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/"

COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    "income",
]

NUM_COLS = [
    "age",
    "education_num",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "capital_net",
    "has_capital",
]
CAT_COLS = [
    "workclass",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "age_group",
    "hours_group",
]

# Seuils minimum de la Phase 1 (critères de succès)
SUCCESS_CRITERIA = {
    "ROC-AUC": 0.85,
    "Recall (>50K)": 0.65,
    "F1 (>50K)": 0.60,
    "Accuracy": 0.80,
}


# ======================================================================
# Fonctions internes (utilisées par prepare_data)
# ======================================================================
def _download_if_missing(data_dir):
    """Télécharge adult.data et adult.test (UCI) s'ils ne sont pas présents."""
    os.makedirs(data_dir, exist_ok=True)
    for filename in ("adult.data", "adult.test"):
        path = os.path.join(data_dir, filename)
        if not os.path.exists(path):
            print(f"Téléchargement de {filename} ...")
            urllib.request.urlretrieve(UCI_URL + filename, path)  # nosec B310


def _feature_engineering(df):
    """Phase 3.3 : crée capital_net, has_capital, age_group, hours_group."""
    df = df.copy()
    df["capital_net"] = df["capital_gain"] - df["capital_loss"]
    df["has_capital"] = ((df["capital_gain"] > 0) | (df["capital_loss"] > 0)).astype(
        int
    )
    df["age_group"] = pd.cut(
        df["age"],
        bins=[0, 25, 35, 45, 55, 65, 100],
        labels=["<25", "25-34", "35-44", "45-54", "55-64", "65+"],
    ).astype(object)
    df["hours_group"] = pd.cut(
        df["hours_per_week"],
        bins=[0, 30, 40, 50, 100],
        labels=["Part-time", "Full-time", "Overtime", "Very-high"],
    ).astype(object)
    return df


def _build_preprocessor():
    """Phase 3.4 : numériques -> médiane + StandardScaler ; catégorielles -> mode + One-Hot."""
    numeric = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [("num", numeric, NUM_COLS), ("cat", categorical, CAT_COLS)]
    )


# ======================================================================
# 1) prepare_data
# ======================================================================
def prepare_data(data_dir="data", preprocessor_path="preprocessor.joblib"):
    """
    Charge et prétraite les données.

    Étapes : chargement -> nettoyage cible -> suppression fnlwgt
             -> feature engineering -> cible binaire -> preprocessing.
    Le preprocessor est ajusté sur le TRAIN seulement (pas de data leakage)
    puis sauvegardé dans preprocessor_path.

    Retourne : x_train, x_test, y_train, y_test
    """
    # Chargement ("?" = valeur manquante)
    _download_if_missing(data_dir)
    args = dict(header=None, names=COLUMNS, skipinitialspace=True, na_values="?")
    df_train = pd.read_csv(os.path.join(data_dir, "adult.data"), **args)
    df_test = pd.read_csv(os.path.join(data_dir, "adult.test"), skiprows=1, **args)

    # Nettoyage de la cible (le fichier test a un "." en fin de valeur)
    for df in (df_train, df_test):
        df["income"] = df["income"].str.strip().str.rstrip(".")

    # Suppression de fnlwgt (poids statistique, non prédictif)
    df_train = df_train.drop(columns=["fnlwgt"])
    df_test = df_test.drop(columns=["fnlwgt"])

    # Feature engineering
    df_train = _feature_engineering(df_train)
    df_test = _feature_engineering(df_test)

    # Cible binaire : 1 si >50K, sinon 0
    y_train = (df_train["income"] == ">50K").astype(int)
    y_test = (df_test["income"] == ">50K").astype(int)

    # Preprocessing : fit sur train, transform sur train et test
    preprocessor = _build_preprocessor()
    x_train = preprocessor.fit_transform(df_train[NUM_COLS + CAT_COLS])
    x_test = preprocessor.transform(df_test[NUM_COLS + CAT_COLS])

    # Sauvegarde du preprocessor pour une utilisation ultérieure
    joblib.dump(preprocessor, preprocessor_path)

    return x_train, x_test, y_train, y_test


# ======================================================================
# 2) train_model
# ======================================================================
def _configure_mlflow():
    """Configure le serveur et l'expérience MLflow."""
    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        "http://127.0.0.1:5000",
    )
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("Adult_Census_Income")


def train_model(
    x_train,
    y_train,
    model_name="decision_tree",
    mlflow_tracking=False,
    max_depth=10,
):
    """
    Entraîne un modèle de classification.

    mlflow_tracking : active le suivi MLflow si True.
    """
    if model_name == "decision_tree":
        model = DecisionTreeClassifier(
            max_depth=max_depth,
            class_weight="balanced",
            random_state=42,
        )
        params = {
            "model_name": model_name,
            "max_depth": max_depth,
            "class_weight": "balanced",
            "random_state": 42,
        }

    elif model_name == "knn":
        model = KNeighborsClassifier(n_neighbors=15)
        params = {
            "model_name": model_name,
            "n_neighbors": 15,
        }

    else:
        raise ValueError("model_name doit être 'decision_tree' ou 'knn'")

    model.fit(x_train, y_train)

    if mlflow_tracking:
        _configure_mlflow()

        try:
            git_commit = subprocess.run(  # nosec B603, B607
                ["git", "rev-parse", "--short", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        except (subprocess.CalledProcessError, OSError):
            git_commit = "unknown"

        with mlflow.start_run(run_name=f"{model_name}_training") as run:
            mlflow.log_params(params)
            mlflow.log_params(
                {
                    "n_train_samples": len(y_train),
                    "n_features": x_train.shape[1],
                }
            )
            mlflow.set_tags(
                {
                    "project": "Adult Census Income",
                    "model_name": model_name,
                    "git_commit": git_commit,
                }
            )

            input_example = x_train[:5]
            if hasattr(input_example, "toarray"):
                input_example = input_example.toarray()

            mlflow.sklearn.log_model(
                model,
                name="model",
                input_example=input_example,
                skops_trusted_types=["sklearn.tree._tree.Tree"],
            )

            model._mlflow_run_id = run.info.run_id
            print(f"MLflow Run ID: {run.info.run_id}")

    return model


# ======================================================================
# 3) evaluate_model
# ======================================================================
def evaluate_model(model, x_test, y_test):
    """Évalue le modèle et enregistre les métriques dans MLflow si activé."""
    if len(set(y_test)) < 2:
        raise ValueError(
            "Les données de test doivent contenir les deux classes (0 et 1)."
        )

    y_pred = model.predict(x_test)
    y_proba = model.predict_proba(x_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision (>50K)": precision_score(y_test, y_pred),
        "Recall (>50K)": recall_score(y_test, y_pred),
        "F1 (>50K)": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_proba),
        "FP": int(fp),
        "FN": int(fn),
    }

    print(classification_report(y_test, y_pred, target_names=["<=50K", ">50K"]))
    print(f"Accuracy: {metrics['Accuracy']:.4f}")
    print(f"Faux positifs (FP) : {fp}  |  Faux négatifs (FN) : {fn}\n")
    print("Critères de succès (Phase 1) :")

    for name, minimum in SUCCESS_CRITERIA.items():
        status = "OK " if metrics[name] >= minimum else "NON"
        print(f"  [{status}] {name:15s} = {metrics[name]:.4f}  (minimum {minimum})")

    run_id = getattr(model, "_mlflow_run_id", None)

    if run_id:
        _configure_mlflow()

        report = classification_report(
            y_test,
            y_pred,
            target_names=["<=50K", ">50K"],
            output_dict=True,
        )

        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics(
                {
                    "accuracy": float(metrics["Accuracy"]),
                    "precision_gt50k": float(metrics["Precision (>50K)"]),
                    "recall_gt50k": float(metrics["Recall (>50K)"]),
                    "f1_gt50k": float(metrics["F1 (>50K)"]),
                    "roc_auc": float(metrics["ROC-AUC"]),
                    "false_positives": float(fp),
                    "false_negatives": float(fn),
                }
            )

            mlflow.log_dict(report, "evaluation/classification_report.json")

            mlflow.log_dict(
                {
                    "labels": ["<=50K", ">50K"],
                    "matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
                },
                "evaluation/confusion_matrix.json",
            )

        print(f"Métriques enregistrées dans MLflow Run : {run_id}")

    return metrics


# ======================================================================
# 4) save_model
# ======================================================================
def save_model(model, model_path="model.joblib"):
    """Sauvegarde le modèle entraîné avec joblib."""
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")


# ======================================================================
# 5) load_model
# ======================================================================
def load_model(model_path="model.joblib"):
    """Charge un modèle sauvegardé."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"{model_path} introuvable : lancez d'abord --train")
    model = joblib.load(model_path)
    print(f"Model loaded from {model_path}")
    return model


# ======================================================================
# 6) predict
# ======================================================================
def predict(features, model_path="model.joblib"):
    """Prédit (0 = <=50K, 1 = >50K) à partir de données déjà préparées."""
    model = joblib.load(model_path)
    return model.predict(features)
