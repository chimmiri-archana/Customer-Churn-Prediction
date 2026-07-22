import joblib
import pandas as pd

# Load trained model
model = joblib.load("models/best_model.pkl")

# Load saved encoders
encoders = joblib.load("models/encoders.pkl")


def predict_churn(customer_data):
    """
    Predict customer churn using the trained model.
    """

    input_df = pd.DataFrame([customer_data])

    # Encode categorical columns using saved LabelEncoders
    for column in input_df.columns:

        if column in encoders:

            encoder = encoders[column]

            input_df[column] = encoder.transform(
                input_df[column].astype(str)
            )

    prediction = model.predict(input_df)[0]

    probability = model.predict_proba(input_df)[0][1]

    return prediction, probability