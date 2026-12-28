
import argparse
import subprocess
import sys
from pathlib import Path

from prefect import flow, task

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Churn_Modelling.csv"
MODEL_PATH = BASE_DIR / "classifier.joblib"
REQUIREMENTS_PATH = BASE_DIR / "requirements.txt"


# =========================
# PREFECT TASKS
# =========================

@task(name="Install dependencies")
def install_dependencies_task():
    """Install the packages listed in requirements.txt."""
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", str(REQUIREMENTS_PATH)],
        check=True,
    )
    print("Dependencies installed successfully!")


@task(name="Prepare data")
def prepare_data_task():
    """Load and prepare the customer churn dataset."""
    return prepare_data(DATA_PATH)


@task(name="Train model")
def train_model_task(X_train, y_train):
    """Train the Random Forest model."""
    return train_model(X_train, y_train)


@task(name="Save model")
def save_model_task(model):
    """Save the trained model."""
    save_model(model, MODEL_PATH)
    return str(MODEL_PATH)


@task(name="Load model")
def load_model_task():
    """Load the previously saved model."""
    return load_model(MODEL_PATH)


@task(name="Evaluate model")
def evaluate_model_task(model, X_test, y_test):
    """Evaluate the model and return its accuracy."""
    return evaluate_model(model, X_test, y_test)


@task(name="Make prediction")
def prediction_task(model, X_test):
    """Predict whether a customer will leave the bank."""
    sample_customer = X_test.iloc[[0]]
    prediction = model.predict(sample_customer)

    if prediction[0] == 1:
        result = "Customer will leave the bank."
    else:
        result = "Customer will stay with the bank."

    print("Example prediction:", result)
    return result

@task(name="Start FastAPI")
def start_api_task():
    """Start the FastAPI application using Uvicorn."""

    print("Starting FastAPI server...")

    subprocess.run(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--reload",
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
        ],
        cwd=BASE_DIR,
        check=True,
    )
# =========================
# PREFECT FLOWS
# =========================

@flow(name="all", log_prints=True)
def all_flow():
    """Run the complete customer churn ML pipeline."""

    install_dependencies_task()

    X_train, X_test, y_train, y_test = prepare_data_task()

    model = train_model_task(X_train, y_train)

    save_model_task(model)

    loaded_model = load_model_task()

    accuracy = evaluate_model_task(
        loaded_model,
        X_test,
        y_test,
    )

    prediction_task(loaded_model, X_test)

    print("Complete pipeline finished!")
    print(f"Final accuracy: {accuracy * 100:.2f}%")

    return accuracy


@flow(name="train", log_prints=True)
def train_flow():
    """Prepare the data and train the model."""

    X_train, X_test, y_train, y_test = prepare_data_task()

    model = train_model_task(X_train, y_train)

    print("Training flow completed!")

    return model


@flow(name="evaluate", log_prints=True)
def evaluate_flow():
    """Load the saved model and evaluate its performance."""

    X_train, X_test, y_train, y_test = prepare_data_task()

    model = load_model_task()

    accuracy = evaluate_model_task(
        model,
        X_test,
        y_test,
    )

    print(f"Evaluation accuracy: {accuracy * 100:.2f}%")

    return accuracy

@flow(name="api", log_prints=True)
def api_flow():
    """Launch the FastAPI prediction service."""

    start_api_task()
# =========================
# MAIN PROGRAM
# =========================


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Customer Churn Prediction - Prefect Pipeline"
    )

    parser.add_argument(
        "--flow",
        required=True,
        choices=["all", "train", "entrainement", "evaluate", "api"],
        help="Choose which Prefect flow to execute.",
    )

    args = parser.parse_args()

    if args.flow == "all":
        all_flow()

    elif args.flow in ["train", "entrainement"]:
        train_flow()

    elif args.flow == "evaluate":
        evaluate_flow()

    elif args.flow == "api":
        api_flow()

