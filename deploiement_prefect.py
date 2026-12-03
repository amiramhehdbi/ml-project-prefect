"""Déploiements Prefect pour le projet ML."""

from pathlib import Path

from pipeline_prefect import (
    all_flow,
    train_flow,
    evaluate_flow,
)

SOURCE = str(Path(__file__).resolve().parent)

# 1. Pipeline complet : exécution quotidienne à 02h00 (Tunisie)
all_flow.from_source(
    source=SOURCE,
    entrypoint="pipeline_prefect.py:all_flow",
).deploy(
    name="ml-pipeline-all",
    work_pool_name="local-pool",
    cron="0 1 * * *",
)

# 2. Entraînement : lancement manuel
train_flow.from_source(
    source=SOURCE,
    entrypoint="pipeline_prefect.py:train_flow",
).deploy(
    name="ml-pipeline-train",
    work_pool_name="local-pool",
)

# 3. Évaluation : lancement manuel
evaluate_flow.from_source(
    source=SOURCE,
    entrypoint="pipeline_prefect.py:evaluate_flow",
).deploy(
    name="ml-pipeline-evaluate",
    work_pool_name="local-pool",
)
