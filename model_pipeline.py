
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn

from pathlib import Path
from contextlib import contextmanager

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =========================
# MLFLOW CONFIGURATION
# =========================

BASE_DIR = Path(__file__).resolve().parent

TRACKING_URI = f"sqlite:///{BASE_DIR / 'mlflow.db'}"

mlflow.set_tracking_uri(TRACKING_URI)

mlflow.set_experiment("Customer-Churn-Prediction")


@contextmanager
def ensure_mlflow_run(run_name):
    """
    Reuse an existing MLflow run when one is active.
    Otherwise, create a new run.
    """

    if mlflow.active_run() is not None:
        yield
    else:
        with mlflow.start_run(run_name=run_name):
            yield


# =========================
# 1. PREPARE THE DATA
# =========================

def prepare_data(data_path):
    """Load, clean and prepare the customer churn dataset."""

    df = pd.read_csv(data_path)

    columns_to_drop = [
        "RowNumber",
        "CustomerId",
        "Surname",
        "Geography",
    ]

    df = df.drop(columns=columns_to_drop)

    df["Gender"] = df["Gender"].map({
        "Female": 0,
        "Male": 1,
    })

    X = df.drop("Exited", axis=1)
    y = df["Exited"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=1,
    )

    print("Data preparation completed!")
    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    return X_train, X_test, y_train, y_test


# =========================
# 2. TRAIN THE MODEL
# =========================

def train_model(X_train, y_train):
    """Train a Random Forest and log it with MLflow."""

    n_estimators = 100
    random_state = 42

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
    )

    with ensure_mlflow_run("RandomForest-Training"):

        # Log model parameters
        mlflow.log_param("model_type", "RandomForestClassifier")
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("random_state", random_state)
        mlflow.log_param("training_samples", len(X_train))

        # Train model
        model.fit(X_train, y_train)

        # Log trained model
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="random_forest_model",
            skops_trusted_types=["sklearn.tree._tree.Tree"]

        )

    print("Model training completed!")
    print("Model and parameters logged to MLflow!")

    return model


# =========================
# 3. EVALUATE THE MODEL
# =========================

def evaluate_model(model, X_test, y_test):
    """Evaluate the model and log metrics and artifacts."""

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    report = classification_report(
        y_test,
        y_pred,
        output_dict=True,
        zero_division=0,
    )

    precision = report["weighted avg"]["precision"]
    recall = report["weighted avg"]["recall"]
    f1_score = report["weighted avg"]["f1-score"]

    print("\nAccuracy score:", accuracy * 100, "%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    with ensure_mlflow_run("RandomForest-Evaluation"):

        # Log evaluation metrics
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1_score)

        # Create confusion matrix
        matrix = confusion_matrix(y_test, y_pred)

        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix,
        )

        display.plot(cmap="Blues")
        plt.title("Customer Churn - Confusion Matrix")
        plt.tight_layout()

        confusion_matrix_path = BASE_DIR / "confusion_matrix.png"

        plt.savefig(confusion_matrix_path)
        plt.close()

        # Log confusion matrix as an MLflow artifact
        mlflow.log_artifact(str(confusion_matrix_path))

    print("Evaluation metrics logged to MLflow!")
    print("Confusion matrix logged as an artifact!")

    return accuracy


# =========================
# 4. SAVE THE MODEL
# =========================

def save_model(model, model_path):
    """Save the trained model using Joblib."""

    joblib.dump(model, model_path)

    print("Model saved successfully:", model_path)


# =========================
# 5. LOAD THE MODEL
# =========================

def load_model(model_path):
    """Load a previously saved model."""

    model = joblib.load(model_path)

    print("Model loaded successfully!")

    return model

