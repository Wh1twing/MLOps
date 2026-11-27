"""
main.py
Exécute les étapes du pipeline via des arguments CLI.
"""

import argparse

from model_pipeline import (
    evaluate_model,
    load_model,
    predict_customer,
    prepare_data,
    save_model,
    train_model,
)

DATA_PATH = "Churn_Modelling.csv"
MODEL_PATH = "classifier.joblib"


def print_results(results):
    """Afficher les métriques d'évaluation."""
    print(f"Accuracy score : {results['accuracy'] * 100:.2f} %")
    print("Matrice de confusion :")
    print(results["confusion_matrix"])
    print("Rapport de classification :")
    print(results["report"])


def main():
    parser = argparse.ArgumentParser(description="Pipeline ML - Churn Modelling")
    parser.add_argument("--data", default=DATA_PATH, help="Chemin du fichier CSV")
    parser.add_argument("--model", default=MODEL_PATH, help="Chemin du modèle .joblib")
    parser.add_argument("--prepare", action="store_true", help="Préparer les données")
    parser.add_argument("--train", action="store_true", help="Entraîner et sauvegarder le modèle")
    parser.add_argument("--evaluate", action="store_true", help="Charger le modèle et l'évaluer")
    parser.add_argument(
        "--predict",
        nargs=9,
        type=float,
        metavar="VAL",
        help="Prédire pour un client (CreditScore Gender Age Tenure Balance "
        "NumOfProducts HasCrCard IsActiveMember EstimatedSalary)",
    )
    parser.add_argument("--all", action="store_true", help="Exécuter prepare + train + evaluate")
    args = parser.parse_args()

    if not any([args.prepare, args.train, args.evaluate, args.predict, args.all]):
        parser.print_help()
        return

    if args.prepare or args.train or args.evaluate or args.all:
        x_train, x_test, y_train, y_test = prepare_data(args.data)
        print(f"Données préparées : train={x_train.shape}, test={x_test.shape}")

    if args.train or args.all:
        model = train_model(x_train, y_train)
        save_model(model, args.model)

    if args.evaluate or args.all:
        model = load_model(args.model)
        print_results(evaluate_model(model, x_test, y_test))

    if args.predict:
        model = load_model(args.model)
        result = predict_customer(model, args.predict)
        print("Prédiction :", "client susceptible de partir (1)" if result else "client fidèle (0)")


if __name__ == "__main__":
    main()
