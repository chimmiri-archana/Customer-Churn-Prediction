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

    df = df.copy()

    # Encode categorical columns
    encoder = LabelEncoder()

    for column in df.columns:
        if df[column].dtype != "int64" and df[column].dtype != "float64":
            df[column] = encoder.fit_transform(df[column].astype(str))

    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42)
    }

    results = []

    best_model = None
    best_accuracy = 0
    best_name = ""

    os.makedirs("models", exist_ok=True)

    for name, model in models.items():

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        results.append({
            "Model": name,
            "Accuracy": accuracy
        })

        filename = name.lower().replace(" ", "_") + ".pkl"

        joblib.dump(
            model,
            f"models/{filename}"
        )

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = model
            best_name = name

    joblib.dump(
        best_model,
        "models/best_model.pkl"
    )

    results_df = pd.DataFrame(results)

    print("\n")
    print("=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    print(results_df.sort_values(by="Accuracy", ascending=False))

    print("\nBest Model :", best_name)
    print("Accuracy   :", round(best_accuracy * 100, 2), "%")

    return best_model, best_name, results_df, X_test, y_test