import os
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)


def evaluate_model(
    model,
    model_name,
    results_df,
    X_test,
    y_test
):
    """
    Evaluate the best model and save evaluation graphs.
    """

    os.makedirs("images", exist_ok=True)

    predictions = model.predict(X_test)

    print("\n" + "=" * 60)
    print("BEST MODEL")
    print("=" * 60)
    print(model_name)

    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    print(results_df.sort_values(by="Accuracy", ascending=False))

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    print("\n" + "=" * 60)
    print("ACCURACY")
    print("=" * 60)
    print(round(accuracy * 100, 2), "%")

    print("\n" + "=" * 60)
    print("CLASSIFICATION REPORT")
    print("=" * 60)
    print(
        classification_report(
            y_test,
            predictions
        )
    )

    cm = confusion_matrix(
        y_test,
        predictions
    )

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

    plt.savefig(
        "images/confusion_matrix.png"
    )

    plt.show()

    print("\nConfusion Matrix saved successfully.")
