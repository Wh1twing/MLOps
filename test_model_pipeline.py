"""Tests unitaires de model_pipeline.py (exécutés avec pytest)."""

import numpy as np
import pandas as pd
import pytest

from model_pipeline import (
    FEATURE_NAMES,
    evaluate_model,
    load_model,
    predict_customer,
    prepare_data,
    save_model,
    train_model,
)


@pytest.fixture
def sample_csv(tmp_path):
    """Crée un petit CSV synthétique au même format que Churn_Modelling.csv."""
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame(
        {
            "RowNumber": range(1, n + 1),
            "CustomerId": range(15000000, 15000000 + n),
            "Surname": ["Test"] * n,
            "CreditScore": rng.integers(350, 850, n),
            "Geography": rng.choice(["France", "Spain", "Germany"], n),
            "Gender": rng.choice(["Female", "Male"], n),
            "Age": rng.integers(18, 80, n),
            "Tenure": rng.integers(0, 10, n),
            "Balance": rng.uniform(0, 200000, n),
            "NumOfProducts": rng.integers(1, 4, n),
            "HasCrCard": rng.integers(0, 2, n),
            "IsActiveMember": rng.integers(0, 2, n),
            "EstimatedSalary": rng.uniform(10000, 150000, n),
            "Exited": rng.integers(0, 2, n),
        }
    )
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    return str(path)


def test_prepare_data_shapes(sample_csv):
    x_train, x_test, y_train, y_test = prepare_data(sample_csv)
    assert x_train.shape == (160, 9)
    assert x_test.shape == (40, 9)
    assert list(x_train.columns) == FEATURE_NAMES
    assert len(y_train) == 160 and len(y_test) == 40


def test_prepare_data_file_not_found():
    with pytest.raises(FileNotFoundError):
        prepare_data("fichier_inexistant.csv")


def test_train_save_load_evaluate_predict(sample_csv, tmp_path):
    x_train, x_test, y_train, y_test = prepare_data(sample_csv)
    model = train_model(x_train, y_train, n_estimators=10)

    results = evaluate_model(model, x_test, y_test)
    assert 0.0 <= results["accuracy"] <= 1.0

    model_path = str(tmp_path / "model.joblib")
    save_model(model, model_path)
    loaded = load_model(model_path)
    assert predict_customer(loaded, [850, 0, 43, 2, 125510.82, 1, 1, 1, 79084.10]) in (0, 1)


def test_load_model_missing():
    with pytest.raises(FileNotFoundError):
        load_model("modele_inexistant.joblib")


def test_predict_customer_wrong_length(sample_csv):
    x_train, _, y_train, _ = prepare_data(sample_csv)
    model = train_model(x_train, y_train, n_estimators=5)
    with pytest.raises(ValueError):
        predict_customer(model, [1, 2, 3])
