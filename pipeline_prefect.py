"""
pipeline_prefect.py
-------------------
Orchestration du pipeline ML avec Prefect (tasks + flows).

Exemples :
    python pipeline_prefect.py --flow install
    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow train        (alias : entrainement)
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow predict
    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow api
"""

import argparse
import subprocess
import sys

from prefect import flow, get_run_logger, task

from main import DATA_PATH, MODEL_PATH, print_results
from model_pipeline import (
    evaluate_model,
    load_model,
    predict_customer,
    prepare_data,
    save_model,
    train_model,
)

# On ne cible que les fichiers du projet (évite de scanner venv/ et le reste)
PROJECT_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py", "app.py"]
TEST_FILES = ["test_model_pipeline.py"]
SAMPLE_CUSTOMER = [850, 0, 43, 2, 125510.82, 1, 1, 1, 79084.10]


def run_command(command):
    """Exécuter une commande avec l'interpréteur du venv et retourner le résultat."""
    logger = get_run_logger()
    logger.info("Commande : %s", " ".join(command))
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.stdout:
        logger.info(result.stdout)
    if result.stderr:
        logger.info(result.stderr)
    return result


# ----------------------------------------------------------------------------
# TASKS - code et environnement
# ----------------------------------------------------------------------------
@task(name="Installer les dépendances", retries=1, retry_delay_seconds=10)
def install_dependencies():
    """Installer les dépendances listées dans requirements.txt."""
    result = run_command(
        [sys.executable, "-m", "pip", "install", "--default-timeout=300", "-r", "requirements.txt"]
    )
    if result.returncode != 0:
        raise RuntimeError("Échec de l'installation des dépendances.")


@task(name="Formatage du code")
def format_code():
    """Formater les fichiers du projet avec black."""
    result = run_command([sys.executable, "-m", "black", "--line-length", "100"] + PROJECT_FILES)
    if result.returncode != 0:
        raise RuntimeError("Échec du formatage (black).")


@task(name="Qualité du code")
def check_quality():
    """Analyser la qualité du code avec flake8 (rapport, non bloquant)."""
    logger = get_run_logger()
    result = run_command([sys.executable, "-m", "flake8", "--max-line-length=100"] + PROJECT_FILES)
    if result.returncode != 0:
        logger.warning("flake8 a signalé des problèmes de qualité (voir les logs).")


@task(name="Sécurité du code")
def check_security():
    """Analyser la sécurité du code avec bandit (rapport, non bloquant)."""
    logger = get_run_logger()
    result = run_command([sys.executable, "-m", "bandit", "-q", "-ll"] + PROJECT_FILES)
    if result.returncode != 0:
        logger.warning("bandit a signalé des problèmes de sécurité (voir les logs).")


@task(name="Tests unitaires")
def run_unit_tests():
    """Exécuter les tests unitaires avec pytest (bloquant en cas d'échec)."""
    result = run_command([sys.executable, "-m", "pytest", "-q"] + TEST_FILES)
    if result.returncode != 0:
        raise RuntimeError("Des tests unitaires ont échoué.")


# ----------------------------------------------------------------------------
# TASKS - données et modèle (appellent les fonctions de model_pipeline / main)
# ----------------------------------------------------------------------------
@task(name="Préparation des données")
def prepare_task(data_path=DATA_PATH):
    """Charger et prétraiter les données."""
    return prepare_data(data_path)


@task(name="Entraînement du modèle")
def train_task(x_train, y_train):
    """Entraîner le modèle."""
    return train_model(x_train, y_train)


@task(name="Sauvegarde du modèle")
def save_task(model, path=MODEL_PATH):
    """Sauvegarder le modèle."""
    save_model(model, path)


@task(name="Chargement du modèle")
def load_task(path=MODEL_PATH):
    """Charger le modèle sauvegardé."""
    return load_model(path)


@task(name="Évaluation du modèle")
def evaluate_task(model, x_test, y_test):
    """Évaluer le modèle et afficher les métriques."""
    results = evaluate_model(model, x_test, y_test)
    print_results(results)
    return results["accuracy"]


@task(name="Prédiction")
def predict_task(model, values=None):
    """Prédire le churn pour un client exemple."""
    logger = get_run_logger()
    prediction = predict_customer(model, values or SAMPLE_CUSTOMER)
    logger.info("Prédiction : %s", "churn (1)" if prediction else "fidèle (0)")
    return prediction


@task(name="Lancement de l'API")
def run_api():
    """Lancer l'API FastAPI avec uvicorn."""
    logger = get_run_logger()
    command = [
        sys.executable,
        "-m",
        "uvicorn",
        "app:app",
        "--reload",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
    ]
    logger.info("Commande : %s", " ".join(command))
    subprocess.run(command, check=True)


# ----------------------------------------------------------------------------
# FLOWS
# ----------------------------------------------------------------------------
@flow(name="install")
def install_flow():
    """Flow : installation des dépendances."""
    install_dependencies()


@flow(name="code")
def code_flow():
    """Flow : dépendances, formatage, qualité, sécurité et tests unitaires."""
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_unit_tests()


@flow(name="train")
def train_flow():
    """Flow : préparation des données et entraînement (modèle sauvegardé)."""
    x_train, _, y_train, _ = prepare_task()
    model = train_task(x_train, y_train)
    save_task(model)


@flow(name="evaluate")
def evaluate_flow():
    """Flow : chargement du modèle et évaluation."""
    _, x_test, _, y_test = prepare_task()
    model = load_task()
    evaluate_task(model, x_test, y_test)


@flow(name="predict")
def predict_flow():
    """Flow : chargement du modèle et prédiction sur un client exemple."""
    model = load_task()
    predict_task(model)


@flow(name="api")
def api_flow():
    """Flow : lancement de l'API FastAPI."""
    run_api()


@flow(name="all")
def all_flow():
    """Flow complet : code -> préparation -> entraînement -> sauvegarde -> évaluation."""
    code_flow()
    x_train, x_test, y_train, y_test = prepare_task()
    model = train_task(x_train, y_train)
    save_task(model)
    evaluate_task(model, x_test, y_test)


FLOWS = {
    "install": install_flow,
    "code": code_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "predict": predict_flow,
    "api": api_flow,
    "all": all_flow,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Prefect - Churn Modelling")
    parser.add_argument("--flow", choices=sorted(FLOWS), default="all", help="Flow à lancer")
    args = parser.parse_args()
    FLOWS[args.flow]()
