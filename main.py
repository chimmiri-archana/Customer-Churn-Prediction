from src.data_loader import load_data
from src.preprocessing import explore_data, preprocess_data
from src.eda import (
    plot_churn_distribution,
    plot_gender_vs_churn,
    plot_contract_vs_churn,
    plot_internet_service,
    plot_payment_method,
    plot_monthly_charges,
    plot_tenure,
    plot_correlation_heatmap,
)

from src.train import train_model
from src.evaluate_model import evaluate_model


def main():

    print("=" * 60)
    print("CUSTOMER CHURN PREDICTION PROJECT")
    print("=" * 60)

    # Load Dataset
    print("\nLoading Dataset...")
    df = load_data("data/customer_churn.csv")

    # Data Understanding
    print("\nExploring Dataset...")
    explore_data(df)

    # Data Preprocessing
    print("\nPreprocessing Dataset...")
    df = preprocess_data(df)

    # Exploratory Data Analysis
    print("\nGenerating EDA Visualizations...")

    plot_churn_distribution(df)
    plot_gender_vs_churn(df)
    plot_contract_vs_churn(df)
    plot_internet_service(df)
    plot_payment_method(df)
    plot_monthly_charges(df)
    plot_tenure(df)
    plot_correlation_heatmap(df)

    # Train Multiple Models
    print("\nTraining Machine Learning Models...")

    best_model, best_model_name, results_df, X_test, y_test = train_model(df)

    # Evaluate Best Model
    print("\nEvaluating Best Model...")

    evaluate_model(
        best_model,
        best_model_name,
        results_df,
        X_test,
        y_test
    )

    print("\n" + "=" * 60)
    print("PROJECT COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print("\nEDA graphs saved in images/")
    print("Evaluation graphs saved in images/")
    print("Models saved in models/")


if __name__ == "__main__":
    main()