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
    python pipeline_prefect.py --flow api
    python pipeline_prefect.py --flow docker
    python pipeline_prefect.py --flow cd
    python pipeline_prefect.py --flow all
"""

import argparse
import subprocess
import sys
import time
import urllib.request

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

# Docker
DOCKER_LOCAL_IMAGE = "mohamed_hedi_mehdoui_4das_i16_mlops:latest"
DOCKER_HUB_IMAGE = f"wh1twing/{DOCKER_LOCAL_IMAGE}"
DOCKER_CONTAINER_NAME = "fastapi-churn-container"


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
# TASKS - Docker
# ----------------------------------------------------------------------------
@task(name="Build image Docker", retries=1, retry_delay_seconds=5)
def build_docker_image_task(image_name: str = DOCKER_LOCAL_IMAGE):
    """Construire l'image Docker de l'application FastAPI."""
    result = run_command(["docker", "build", "-t", image_name, "."])
    if result.returncode != 0:
        raise RuntimeError("Échec de la construction de l'image Docker.")
    return image_name


@task(name="Push image sur Docker Hub", retries=2, retry_delay_seconds=10)
def push_docker_image_task(
    local_image: str = DOCKER_LOCAL_IMAGE, remote_image: str = DOCKER_HUB_IMAGE
):
    """Tagger et pousser l'image Docker vers Docker Hub (docker login requis)."""
    tag_res = run_command(["docker", "tag", local_image, remote_image])
    if tag_res.returncode != 0:
        raise RuntimeError("Échec du tag de l'image Docker.")

    push_res = run_command(["docker", "push", remote_image])
    if push_res.returncode != 0:
        raise RuntimeError("Échec du push de l'image sur Docker Hub.")
    return remote_image


@task(name="Lancement conteneur FastAPI")
def run_docker_container_task(
    image_name: str = DOCKER_HUB_IMAGE,
    container_name: str = DOCKER_CONTAINER_NAME,
    port: int = 8000,
):
    """Lancer le conteneur Docker exposant l'API FastAPI."""
    run_command(["docker", "rm", "-f", container_name])
    result = run_command(
        ["docker", "run", "-d", "--name", container_name, "-p", f"{port}:{port}", image_name]
    )
    if result.returncode != 0:
        raise RuntimeError("Échec du lancement du conteneur Docker.")
    time.sleep(3)
    return container_name


@task(
    name="Vérification communication FastAPI / Docker",
    retries=3,
    retry_delay_seconds=3,
)
def verify_container_api_task(url: str = "http://localhost:8000/docs"):
    """Vérifier que l'API FastAPI répond bien depuis le conteneur Docker."""
    logger = get_run_logger()
    with urllib.request.urlopen(url, timeout=10) as resp:  # nosec B310
        logger.info("Réponse FastAPI dans Docker : HTTP %s", resp.status)
        if resp.status != 200:
            raise RuntimeError(f"API inaccessible dans le conteneur : {resp.status}")
        return resp.status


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


@flow(name="docker")
def docker_flow():
    """Flow : build de l'image Docker puis lancement du conteneur en local."""
    build_docker_image_task()
    run_docker_container_task(image_name=DOCKER_LOCAL_IMAGE)
    verify_container_api_task()


@flow(name="cd")
def cd_flow():
    """Flow CD : build image -> push Docker Hub -> run conteneur -> test API."""
    build_docker_image_task()
    push_docker_image_task()
    run_docker_container_task()
    verify_container_api_task()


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
    "docker": docker_flow,
    "cd": cd_flow,
    "all": all_flow,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Prefect - Churn Modelling")
    parser.add_argument("--flow", choices=sorted(FLOWS), default="all", help="Flow à lancer")
    args = parser.parse_args()
    FLOWS[args.flow]()
