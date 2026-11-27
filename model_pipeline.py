"""
model_pipeline.py
Fonctions modularisées du pipeline de prédiction du churn bancaire.
"""

import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

COLUMNS_TO_DROP = ["RowNumber", "CustomerId", "Surname", "Geography"]
TARGET = "Exited"
GENDER_MAPPING = {"Female": 0, "Male": 1}
FEATURE_NAMES = [
    "CreditScore",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]


def prepare_data(data_path, test_size=0.2, random_state=1):
    """Charger et prétraiter les données. Retourne x_train, x_test, y_train, y_test."""
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Fichier de données introuvable : {data_path}")

    df = pd.read_csv(data_path)

    if df.isna().any().any():
        print("Attention : valeurs manquantes détectées, lignes supprimées.")
        df = df.dropna()
    if df.duplicated().any():
        print("Attention : doublons détectés, lignes supprimés.")
        df = df.drop_duplicates()

    df["Gender"] = df["Gender"].map(GENDER_MAPPING)
    df = df.drop(columns=COLUMNS_TO_DROP)

    x = df.drop(columns=[TARGET])
    y = df[TARGET]

    return train_test_split(x, y, test_size=test_size, random_state=random_state)


def train_model(x_train, y_train, n_estimators=100, random_state=42):
    """Entraîner un RandomForestClassifier."""
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test, y_test):
    """Évaluer le modèle. Retourne un dict (accuracy, matrice de confusion, rapport)."""
    y_pred = model.predict(x_test)
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "report": classification_report(y_test, y_pred),
    }


def save_model(model, path="classifier.joblib"):
    """Sauvegarder le modèle entraîné avec joblib."""
    joblib.dump(model, path)
    print(f"Modèle sauvegardé dans : {path}")


def load_model(path="classifier.joblib"):
    """Charger un modèle sauvegardé."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Modèle introuvable : {path}. Lancez d'abord l'entraînement (--train)."
        )
    return joblib.load(path)


def predict_customer(model, values):
    """Prédire le churn (1) ou non (0) pour un client (9 valeurs dans l'ordre FEATURE_NAMES)."""
    if len(values) != len(FEATURE_NAMES):
        raise ValueError(f"{len(FEATURE_NAMES)} valeurs attendues : {FEATURE_NAMES}")
    sample = pd.DataFrame([values], columns=FEATURE_NAMES)
    return int(model.predict(sample)[0])
