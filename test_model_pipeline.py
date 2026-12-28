from model_pipeline import train_model


def test_train_model():
    # Simple example training data
    X_train = [
        [25, 50000],
        [35, 60000],
        [45, 80000],
        [30, 45000],
        [50, 90000],
        [40, 70000],
    ]

    y_train = [0, 0, 1, 0, 1, 1]

    model = train_model(X_train, y_train)

    # Verify that the model was trained
    assert model is not None

    # Verify that the model can make predictions
    predictions = model.predict(X_train)

    assert len(predictions) == len(y_train)
