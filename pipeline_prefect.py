"""
Atelier 3 - Pipeline ML orchestré avec Prefect.

Tasks:
    Installation, qualité, sécurité, tests,
    préparation, entraînement, sauvegarde,
    chargement, évaluation et prédiction.

Flows:
    all, train, evaluate, code, install
"""

import argparse
import subprocess
import sys

from prefect import flow, get_run_logger, task

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)

CODE_FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
]


# ============================================================
# TASKS : Installation et qualité du code
# ============================================================


def _run(command):
    """Exécute une commande et signale toute erreur."""
    logger = get_run_logger()
    logger.info("Commande : %s", " ".join(command))

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
    )

    output = (result.stdout + result.stderr).strip()

    if output:
        logger.info("\n%s", output)

    if result.returncode != 0:
        raise RuntimeError(f"Échec ({result.returncode}) : {' '.join(command)}")


@task(name="1. Installer les dépendances")
def install_dependencies():
    _run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
            "requirements.txt",
        ]
    )


@task(name="Formatage du code")
def format_code():
    _run(
        [
            sys.executable,
            "-m",
            "black",
            *CODE_FILES,
        ]
    )


@task(name="Qualité du code")
def check_quality():
    _run(
        [
            sys.executable,
            "-m",
            "flake8",
            "--max-line-length=100",
            "--extend-ignore=E203",
            *CODE_FILES,
        ]
    )


@task(name="Sécurité du code")
def check_security():
    _run(
        [
            sys.executable,
            "-m",
            "bandit",
            "-q",
            "-ll",
            *CODE_FILES,
        ]
    )


@task(name="Tests unitaires")
def run_unit_tests():
    _run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "test_model_pipeline.py",
        ]
    )


# ============================================================
# TASKS : Machine Learning
# ============================================================


@task(name="2. Préparation des données")
def prepare_data_task():
    return prepare_data()


@task(name="3. Entraînement du modèle")
def train_model_task(x_train, y_train):
    return train_model(x_train, y_train)


@task(name="4. Sauvegarder le modèle")
def save_model_task(model):
    save_model(model)


@task(name="5. Charger le modèle")
def load_model_task():
    return load_model()


@task(name="6. Évaluer le modèle")
def evaluate_model_task(model, x_test, y_test):
    return evaluate_model(model, x_test, y_test)


@task(name="7. Prédire avec le modèle chargé")
def predict_model_task(trained_model, loaded_model, x_test, y_test):
    logger = get_run_logger()

    original_predictions = trained_model.predict(x_test)
    loaded_predictions = loaded_model.predict(x_test)

    same_predictions = (original_predictions == loaded_predictions).all()

    logger.info(
        "Les prédictions du modèle chargé sont identiques : %s",
        same_predictions,
    )

    predictions = loaded_model.predict(x_test)

    logger.info("Prédictions : %s", predictions[:10])
    logger.info("Valeurs réelles : %s", list(y_test.values[:10]))

    return predictions


# ============================================================
# FLOWS
# ============================================================


@flow(name="code")
def code_flow():
    """Vérification du code : formatage, qualité, sécurité et tests."""
    format_code()
    check_quality()
    check_security()
    run_unit_tests()


@flow(name="train")
def train_flow():
    """Préparation des données et entraînement."""
    x_train, x_test, y_train, y_test = prepare_data_task()
    model = train_model_task(x_train, y_train)

    return model


@flow(name="evaluate")
def evaluate_flow():
    """Préparation des données, chargement et évaluation."""
    x_train, x_test, y_train, y_test = prepare_data_task()

    model = load_model_task()

    return evaluate_model_task(model, x_test, y_test)


@flow(name="all")
def all_flow():
    """Pipeline complète du projet Adult Census Income."""

    # 1. Installation et vérification du code
    install_dependencies()
    code_flow()

    # 2. Préparation et entraînement
    x_train, x_test, y_train, y_test = prepare_data_task()
    trained_model = train_model_task(x_train, y_train)

    # 3. Sauvegarde puis chargement du modèle
    save_model_task(trained_model)
    loaded_model = load_model_task()

    # 4. Évaluation et prédiction avec le modèle chargé
    metrics = evaluate_model_task(
        loaded_model,
        x_test,
        y_test,
    )

    predict_model_task(
        trained_model,
        loaded_model,
        x_test,
        y_test,
    )

    return metrics


# ============================================================
# EXECUTION EN LIGNE DE COMMANDE
# ============================================================

FLOWS = {
    "all": all_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "code": code_flow,
}


def main():
    parser = argparse.ArgumentParser(description="Pipeline ML avec Prefect")

    parser.add_argument(
        "--flow",
        choices=FLOWS,
        default="all",
        help="Flow à exécuter",
    )

    args = parser.parse_args()
    FLOWS[args.flow]()


if __name__ == "__main__":
    main()
