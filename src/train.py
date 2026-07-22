from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score

import pandas as pd
import joblib
import os


def train_model(df):
    """
    Train multiple ML models, save encoders,
    compare performance and save the best model.
    """

    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    # -------------------------------
    # Create copy
    # -------------------------------
    df = df.copy()

    # -------------------------------
    # Save Label Encoders
    # -------------------------------

    encoders = {}

    categorical_columns = df.select_dtypes(include=["object"]).columns

    for column in categorical_columns:

        encoder = LabelEncoder()

        df[column] = encoder.fit_transform(df[column].astype(str))

        encoders[column] = encoder

    joblib.dump(
        encoders,
        "models/encoders.pkl"
    )

    print("\nSaved encoders successfully.")

    # -------------------------------
    # Features & Target
    # -------------------------------

    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    # -------------------------------
    # Train Test Split
    # -------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # -------------------------------
    # Models
    # -------------------------------

    models = {

        "Logistic Regression":
            LogisticRegression(
                max_iter=3000,
                random_state=42
            ),

        "Decision Tree":
            DecisionTreeClassifier(
                random_state=42
            ),

        "Random Forest":
            RandomForestClassifier(
                random_state=42
            ),

        "Gradient Boosting":
            GradientBoostingClassifier(
                random_state=42
            )

    }

    results = []

    best_model = None
    best_model_name = ""
    best_accuracy = 0

    # -------------------------------
    # Train Every Model
    # -------------------------------

    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(
            X_train,
            y_train
        )

        predictions = model.predict(X_test)

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        print(
            f"{name} Accuracy : {accuracy:.4f}"
        )

        results.append({
            "Model": name,
            "Accuracy": round(
                accuracy,
                4
            )
        })

        filename = (
            name.lower()
            .replace(" ", "_")
            .replace("-", "_")
            + ".pkl"
        )

        joblib.dump(
            model,
            os.path.join(
                "models",
                filename
            )
        )

        if accuracy > best_accuracy:

            best_accuracy = accuracy
            best_model = model
            best_model_name = name

    # -------------------------------
    # Save Best Model
    # -------------------------------

    joblib.dump(
        best_model,
        "models/best_model.pkl"
    )

    # -------------------------------
    # Save Results
    # -------------------------------

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="Accuracy",
        ascending=False
    )

    results_df.to_csv(
        "results/model_comparison.csv",
        index=False
    )

    print("\n")
    print("=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    print(results_df)

    print("\nBest Model :", best_model_name)
    print(
        "Best Accuracy :",
        round(best_accuracy * 100, 2),
        "%"
    )

    print("\nSaved best_model.pkl")
    print("Saved encoders.pkl")

    return (
        best_model,
        best_model_name,
        results_df,
        X_test,
        y_test
    )