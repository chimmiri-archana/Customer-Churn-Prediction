import os
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)


def evaluate_model(
    model,
    model_name,
    results_df,
    X_test,
    y_test
):
    """
    Evaluate the best model and generate evaluation graphs.
    """

    os.makedirs("images", exist_ok=True)

    predictions = model.predict(X_test)

    # ---------------- Accuracy ----------------

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    print("\n" + "=" * 60)
    print("BEST MODEL")
    print("=" * 60)
    print(model_name)

    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    print(results_df.sort_values(by="Accuracy", ascending=False))

    print("\n" + "=" * 60)
    print("ACCURACY")
    print("=" * 60)
    print(round(accuracy * 100, 2), "%")

    print("\n" + "=" * 60)
    print("CLASSIFICATION REPORT")
    print("=" * 60)
    print(classification_report(y_test, predictions))

    # ---------------- Confusion Matrix ----------------

    cm = confusion_matrix(y_test, predictions)

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"]
    )

    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.tight_layout()

    plt.savefig("images/confusion_matrix.png")

    plt.show()

    print("Confusion Matrix saved.")

    # ---------------- Model Comparison ----------------

    plt.figure(figsize=(8, 5))

    comparison = results_df.sort_values(
        by="Accuracy",
        ascending=False
    )

    sns.barplot(
        data=comparison,
        x="Model",
        y="Accuracy",
        hue="Model",
        palette="viridis",
        legend=False
    )

    plt.title("Model Comparison")
    plt.xlabel("Machine Learning Models")
    plt.ylabel("Accuracy")

    plt.xticks(rotation=15)

    plt.tight_layout()

    plt.savefig(
        "images/model_comparison.png"
    )

    plt.show()

    print("Model Comparison graph saved.")

    # ---------------- Feature Importance ----------------

    if hasattr(model, "feature_importances_"):

        feature_importance = model.feature_importances_

        feature_names = X_test.columns

        importance_df = (
            sns.load_dataset("tips")
        )  # temporary initialization

        import pandas as pd

        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": feature_importance
        })

        importance_df = importance_df.sort_values(
            by="Importance",
            ascending=False
        )

        plt.figure(figsize=(10, 6))

        sns.barplot(
            data=importance_df,
            x="Importance",
            y="Feature",
            hue="Feature",
            palette="mako",
            legend=False
        )

        plt.title("Feature Importance")

        plt.tight_layout()

        plt.savefig(
            "images/feature_importance.png"
        )

        plt.show()

        print("Feature Importance graph saved.")
        