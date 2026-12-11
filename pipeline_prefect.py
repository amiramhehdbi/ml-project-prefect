"""
Atelier 3 - Pipeline ML orchestré avec Prefect.

Flows:
    all, train, evaluate, predict, install, clean, code
"""

import argparse
import shutil
import subprocess  # nosec B404
import sys
from pathlib import Path

from prefect import flow, get_run_logger, task

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)

PROJECT_DIR = Path(__file__).resolve().parent

CODE_FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
]


def _run(command):
    """Exécute une commande dans le dossier du projet."""
    logger = get_run_logger()
    logger.info("Commande : %s", " ".join(command))

    result = subprocess.run(  # nosec B603
        command,
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
    )

    output = (result.stdout + result.stderr).strip()

    if output:
        logger.info("\n%s", output)

    if result.returncode != 0:
        raise RuntimeError(f"Échec ({result.returncode}) : {' '.join(command)}")


@task(name="0. Mettre à jour le dépôt GitHub")
def update_repository():
    """Récupère les dernières modifications du dépôt distant."""
    _run(["git", "pull", "--ff-only"])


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
    _run([sys.executable, "-m", "black", *CODE_FILES])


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


@task(name="2. Préparation des données")
def prepare_data_task():
    return prepare_data()


@task(name="3. Entraînement du modèle")
def train_model_task(x_train, y_train):
    """Entraîne le modèle et active le suivi MLflow."""
    return train_model(
        x_train,
        y_train,
        mlflow_tracking=True,
    )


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


@task(name="Prédiction avec le modèle sauvegardé")
def predict_saved_model_task(model, x_test):
    """Effectue les prédictions avec un modèle déjà chargé."""
    logger = get_run_logger()

    predictions = model.predict(x_test)

    logger.info("Prédictions : %s", predictions[:10])

    return predictions


@task(name="Nettoyer les fichiers générés")
def clean_generated_files():
    """Supprime les modèles et fichiers temporaires générés."""
    logger = get_run_logger()

    files_to_remove = [
        "model.joblib",
        "preprocessor.joblib",
        ".coverage",
    ]

    directories_to_remove = [
        "__pycache__",
        ".pytest_cache",
    ]

    for filename in files_to_remove:
        path = PROJECT_DIR / filename

        if path.is_file():
            path.unlink()
            logger.info("Fichier supprimé : %s", filename)

    for dirname in directories_to_remove:
        path = PROJECT_DIR / dirname

        if path.is_dir():
            shutil.rmtree(path)
            logger.info("Dossier supprimé : %s", dirname)

    logger.info("Nettoyage terminé. Le dossier data est conservé.")


@flow(name="code")
def code_flow():
    """Formatage, qualité, sécurité et tests."""
    format_code()
    check_quality()
    check_security()
    run_unit_tests()


@flow(name="install")
def install_flow():
    """Installation des dépendances du projet."""
    install_dependencies()


@flow(name="clean")
def clean_flow():
    """Nettoyage des fichiers générés."""
    clean_generated_files()


@flow(name="train")
def train_flow():
    """Préparation des données, entraînement et sauvegarde."""
    x_train, x_test, y_train, y_test = prepare_data_task()
    model = train_model_task(x_train, y_train)
    save_model_task(model)
    return model


@flow(name="evaluate")
def evaluate_flow():
    """Chargement du modèle et évaluation."""
    x_train, x_test, y_train, y_test = prepare_data_task()
    model = load_model_task()
    return evaluate_model_task(model, x_test, y_test)


@flow(name="predict")
def predict_flow():
    """Chargement du modèle et prédiction."""
    x_train, x_test, y_train, y_test = prepare_data_task()
    model = load_model_task()
    return predict_saved_model_task(model, x_test)


@flow(name="api")
def api_flow():
    """Lancer l'API FastAPI avec Uvicorn."""
    logger = get_run_logger()
    log_path = PROJECT_DIR / "uvicorn.log"

    command = [
        sys.executable,
        "-m",
        "uvicorn",
        "app:app",
        "--host",
        "127.0.0.1",
        "--port",
        "8001",
    ]

    with open(log_path, "a", encoding="utf-8") as log_file:
        process = subprocess.Popen(  # nosec B603
            command,
            cwd=PROJECT_DIR,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    logger.info("API FastAPI lancée avec PID : %s", process.pid)
    logger.info("Documentation : http://127.0.0.1:8001/docs")
    logger.info("Logs : %s", log_path)


@flow(name="all")
def all_flow():
    """Pipeline complète du projet Adult Census Income."""

    # 0. Mise à jour du dépôt distant
    update_repository()

    # 1. Installation et vérification du code
    install_dependencies()
    code_flow()

    # 2. Préparation et entraînement
    x_train, x_test, y_train, y_test = prepare_data_task()
    trained_model = train_model_task(x_train, y_train)

    # 3. Sauvegarde puis chargement du modèle
    save_model_task(trained_model)
    loaded_model = load_model_task()

    # 4. Évaluation et prédiction
    metrics = evaluate_model_task(loaded_model, x_test, y_test)

    predict_model_task(
        trained_model,
        loaded_model,
        x_test,
        y_test,
    )

    return metrics


FLOWS = {
    "all": all_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "predict": predict_flow,
    "api": api_flow,
    "install": install_flow,
    "clean": clean_flow,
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
