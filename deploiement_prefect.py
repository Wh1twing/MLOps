"""
deploiement_prefect.py
----------------------
Étape 5 : déploiement planifié des flows définis dans pipeline_prefect.py.

Utilisation (depuis ~/ml_project, venv activé) :
    Terminal 1 : prefect server start
    Terminal 2 : prefect config set PREFECT_API_URL="http://127.0.0.1:4200/api"
                 python deploiement_prefect.py
    Terminal 3 : prefect deployment ls
                 prefect deployment run 'all/ml-pipeline-all'
                 prefect deployment run 'train/ml-pipeline-train'
"""

from prefect import serve
from prefect.schedules import Cron

from pipeline_prefect import (
    all_flow,
    code_flow,
    evaluate_flow,
    install_flow,
    predict_flow,
    train_flow,
)

TIMEZONE = "Africa/Tunis"


def main():
    deployments = [
        # Pipeline complet : planifié tous les jours à 02:00
        all_flow.to_deployment(
            name="ml-pipeline-all",
            schedule=Cron("0 2 * * *", timezone=TIMEZONE),
            tags=["full-pipeline", "mlops"],
        ),
        # Flows lancés manuellement (prefect deployment run ...)
        install_flow.to_deployment(
            name="ml-pipeline-install",
            tags=["setup", "mlops"],
        ),
        code_flow.to_deployment(
            name="ml-pipeline-code",
            tags=["code-quality", "mlops"],
        ),
        train_flow.to_deployment(
            name="ml-pipeline-train",
            tags=["training", "mlops"],
        ),
        evaluate_flow.to_deployment(
            name="ml-pipeline-evaluate",
            tags=["evaluation", "mlops"],
        ),
        predict_flow.to_deployment(
            name="ml-pipeline-predict",
            tags=["prediction", "mlops"],
        ),
    ]
    serve(*deployments)


if __name__ == "__main__":
    main()
