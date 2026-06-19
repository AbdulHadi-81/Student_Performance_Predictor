import json
import pickle
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.tree import DecisionTreeRegressor


BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "model"

X_TRAIN_PATH = PROCESSED_DIR / "X_train.csv"
X_TEST_PATH = PROCESSED_DIR / "X_test.csv"
Y_TRAIN_PATH = PROCESSED_DIR / "y_train.csv"
Y_TEST_PATH = PROCESSED_DIR / "y_test.csv"


def load_processed_data():
    required_files = [X_TRAIN_PATH, X_TEST_PATH, Y_TRAIN_PATH, Y_TEST_PATH]
    missing_files = [str(path) for path in required_files if not path.exists()]

    if missing_files:
        raise FileNotFoundError(
            "Processed files are missing. Run training/data_preprocessing.py first.\n"
            f"Missing files: {missing_files}"
        )

    X_train = pd.read_csv(X_TRAIN_PATH)
    X_test = pd.read_csv(X_TEST_PATH)
    y_train = pd.read_csv(Y_TRAIN_PATH).squeeze("columns")
    y_test = pd.read_csv(Y_TEST_PATH).squeeze("columns")

    return X_train, X_test, y_train, y_test


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    rounded_predictions = predictions.round().clip(y_test.min(), y_test.max())

    mse = mean_squared_error(y_test, predictions)

    return {
        "accuracy_score": accuracy_score(y_test, rounded_predictions),
        "mae": mean_absolute_error(y_test, predictions),
        "mse": mse,
        "r2_score": r2_score(y_test, predictions),
    }


def train_models(X_train, y_train):
    models = {
        "linear_regression": LinearRegression(),
        "decision_tree_regressor": DecisionTreeRegressor(
            random_state=42,
            max_depth=5,
        ),
    }

    for model in models.values():
        model.fit(X_train, y_train)

    return models


def choose_best_model(results):
    # Lower MAE/RMSE is better, while higher R2 is better. MAE is used as the
    # main comparison metric because it is easy to explain in grade points.
    return min(results, key=lambda model_name: results[model_name]["mae"])


def save_models(models, results, best_model_name, feature_names):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    with open(MODEL_DIR / "linear_regression_model.pkl", "wb") as file:
        pickle.dump(models["linear_regression"], file)

    with open(MODEL_DIR / "decision_tree_regressor_model.pkl", "wb") as file:
        pickle.dump(models["decision_tree_regressor"], file)

    with open(MODEL_DIR / "best_regression_model.pkl", "wb") as file:
        pickle.dump(models[best_model_name], file)

    with open(MODEL_DIR / "regression_features.pkl", "wb") as file:
        pickle.dump(feature_names, file)

    report = {
        "comparison_metric": "mae",
        "best_model": best_model_name,
        "results": results,
        "features": feature_names,
    }

    with open(MODEL_DIR / "regression_model_comparison.json", "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    with open(MODEL_DIR / "model_evaluation_report.txt", "w", encoding="utf-8") as file:
        file.write("Student Performance Model Evaluation\n")
        file.write("====================================\n\n")
        file.write(
            f"{'Model':<28} {'Accuracy':>10} {'MAE':>10} {'MSE':>10} {'R2 Score':>10}\n"
        )
        file.write("-" * 72 + "\n")

        for model_name, metrics in results.items():
            display_name = model_name.replace("_", " ").title()
            file.write(
                f"{display_name:<28} "
                f"{metrics['accuracy_score']:>10.4f} "
                f"{metrics['mae']:>10.4f} "
                f"{metrics['mse']:>10.4f} "
                f"{metrics['r2_score']:>10.4f}\n"
            )

        file.write("\nBest Performing Model\n")
        file.write("---------------------\n")
        file.write(best_model_name.replace("_", " ").title())


def print_results(results, best_model_name):
    print("\nModel Evaluation Results")
    print("========================")
    print(f"{'Model':<28} {'Accuracy':>10} {'MAE':>10} {'MSE':>10} {'R2 Score':>10}")
    print("-" * 72)

    for model_name, metrics in results.items():
        print(
            f"{model_name.replace('_', ' ').title():<28} "
            f"{metrics['accuracy_score']:>10.4f} "
            f"{metrics['mae']:>10.4f} "
            f"{metrics['mse']:>10.4f} "
            f"{metrics['r2_score']:>10.4f}"
        )

    print("\nBest Model")
    print("==========")
    print(best_model_name.replace("_", " ").title())


def main():
    X_train, X_test, y_train, y_test = load_processed_data()

    print("Processed data loaded successfully")
    print(f"Training rows: {X_train.shape[0]}")
    print(f"Testing rows: {X_test.shape[0]}")
    print(f"Features: {list(X_train.columns)}")

    models = train_models(X_train, y_train)
    results = {
        model_name: evaluate_model(model, X_test, y_test)
        for model_name, model in models.items()
    }
    best_model_name = choose_best_model(results)

    save_models(models, results, best_model_name, list(X_train.columns))
    print_results(results, best_model_name)

    print(f"\nModels and comparison report saved in: {MODEL_DIR}")


if __name__ == "__main__":
    main()
