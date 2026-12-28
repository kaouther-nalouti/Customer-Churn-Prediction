
from pathlib import Path

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model
)


# Project paths
BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "Churn_Modelling.csv"
MODEL_PATH = BASE_DIR / "classifier.joblib"


def main():

    print("===== CUSTOMER CHURN PREDICTION =====")

    # Step 1: Prepare data
    X_train, X_test, y_train, y_test = prepare_data(DATA_PATH)

    # Step 2: Train model
    model = train_model(X_train, y_train)

    # Step 3: Evaluate model
    accuracy = evaluate_model(model, X_test, y_test)

    # Step 4: Save model
    save_model(model, MODEL_PATH)

    # Step 5: Load saved model
    loaded_model = load_model(MODEL_PATH)

    print("\n===== PIPELINE COMPLETED =====")
    print("Final accuracy:", round(accuracy * 100, 2), "%")

    # Example prediction for one customer
    sample_customer = X_test.iloc[[0]]

    prediction = loaded_model.predict(sample_customer)

    if prediction[0] == 1:
        print("Prediction: Customer will leave the bank.")
    else:
        print("Prediction: Customer will stay with the bank.")


if __name__ == "__main__":
    main()
