"""Déploiements Prefect avec les horaires de Tunis."""

from pathlib import Path

from prefect.client.schemas.schedules import CronSchedule

from pipeline_prefect import (
    all_flow,
    train_flow,
    predict_flow,
    evaluate_flow,
    install_flow,
    clean_flow,
    code_flow,
)

SOURCE = str(Path(__file__).resolve().parent)
POOL = "local-pool"


def deploy_flow(flow_function, flow_name, schedule=None):
    """Enregistre un Flow comme Deployment Prefect."""
    flow_function.from_source(
        source=SOURCE,
        entrypoint=f"pipeline_prefect.py:{flow_name}_flow",
    ).deploy(
        name=f"ml-pipeline-{flow_name}",
        work_pool_name=POOL,
        schedule=schedule,
    )


# 1. Pipeline complet : tous les jours à 02h00 (Tunis)
deploy_flow(
    all_flow,
    "all",
    CronSchedule(cron="0 2 * * *", timezone="Africa/Tunis"),
)

# 2. Entraînement : chaque lundi à 03h00 (Tunis)
deploy_flow(
    train_flow,
    "train",
    CronSchedule(cron="0 3 * * 1", timezone="Africa/Tunis"),
)

# 3. Prédiction : chaque heure (Tunis)
deploy_flow(
    predict_flow,
    "predict",
    CronSchedule(cron="0 * * * *", timezone="Africa/Tunis"),
)

# 4 à 7. Déploiements manuels, sans calendrier
deploy_flow(evaluate_flow, "evaluate")
deploy_flow(install_flow, "install")
deploy_flow(clean_flow, "clean")
deploy_flow(code_flow, "code")

print("Les 7 deployments Prefect ont été enregistrés.")
