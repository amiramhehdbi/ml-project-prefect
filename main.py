"""
main.py  -  Exécute les étapes du pipeline via des arguments CLI.

    python3 main.py --prepare     # prépare les données
    python3 main.py --train       # prépare + entraîne + sauvegarde
    python3 main.py --evaluate    # prépare + charge + évalue
    python3 main.py --predict     # prépare + charge + prédit
    python3 main.py --load        # prépare + charge le modèle
    python3 main.py --train --model knn    # choisir le modèle
"""

import argparse

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
    predict,
)


def main():
    parser = argparse.ArgumentParser(description="Pipeline Adult Census Income")
    parser.add_argument("--prepare", action="store_true", help="Prepare the data")
    parser.add_argument(
        "--train", action="store_true", help="Train the model (and save it)"
    )
    parser.add_argument("--evaluate", action="store_true", help="Evaluate the model")
    parser.add_argument(
        "--predict", action="store_true", help="Predict on the test set"
    )
    parser.add_argument("--save", action="store_true", help="Train and save the model")
    parser.add_argument("--load", action="store_true", help="Load the model")
    parser.add_argument(
        "--model",
        choices=["decision_tree", "knn"],
        default="decision_tree",
        help="Model to train",
    )
    args = parser.parse_args()

    if args.prepare:
        prepare_data()
        print("Data prepared.")

    if args.train or args.save:
        x_train, x_test, y_train, y_test = prepare_data()  # Prépare les données
        model = train_model(x_train, y_train, args.model)  # Entraîne le modèle
        save_model(model)  # Sauvegarde le modèle
        print("Model trained and saved.")

    if args.evaluate:
        x_train, x_test, y_train, y_test = prepare_data()  # Prépare les données
        model = load_model()  # Charge le modèle
        evaluate_model(model, x_test, y_test)  # Évalue le modèle

    if args.predict:
        x_train, x_test, y_train, y_test = prepare_data()  # Prépare les données
        predictions = predict(x_test)  # Prédit
        print("10 premières prédictions :", predictions[:10])
        print("10 vraies valeurs        :", y_test.values[:10])

    if args.load:
        prepare_data()
        load_model()


if __name__ == "__main__":
    main()
