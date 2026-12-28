
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt


# 1. Prepare the data
def prepare_data(data_path):
    """Load, clean and prepare the customer churn dataset."""

    df = pd.read_csv(data_path)

    # Remove unnecessary columns
    columns_to_drop = ['RowNumber', 'CustomerId', 'Surname', 'Geography']
    df = df.drop(columns=columns_to_drop)

    # Encode Gender
    df['Gender'] = df['Gender'].map({
        'Female': 0,
        'Male': 1
    })

    # Separate features and target
    X = df.drop('Exited', axis=1)
    y = df['Exited']

    # Split dataset into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=1
    )

    print("Data preparation completed!")
    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    return X_train, X_test, y_train, y_test


# 2. Train the model
def train_model(X_train, y_train):
    """Train a Random Forest classification model."""

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    print("Model training completed!")

    return model


# 3. Evaluate the model
def evaluate_model(model, X_test, y_test):
    """Evaluate the model using accuracy and classification metrics."""

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print("\nAccuracy score:", accuracy * 100, "%")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Confusion matrix
    matrix = confusion_matrix(y_test, y_pred)

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix
    )

    display.plot(cmap='Blues')
    plt.title("Customer Churn - Confusion Matrix")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")
    plt.show()

    return accuracy


# 4. Save the model
def save_model(model, model_path):
    """Save the trained model using Joblib."""

    joblib.dump(model, model_path)

    print("Model saved successfully:", model_path)


# 5. Load the model
def load_model(model_path):
    """Load a previously saved model."""

    model = joblib.load(model_path)

    print("Model loaded successfully!")

    return model
