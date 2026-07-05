from src.data_loader import load_data
from src.data_understanding import dataset_overview, check_data_quality
from src.preprocessing import preprocess_data
from src.eda import plot_churn_distribution


def main():
    print("Loading dataset...\n")

    # Step 1: Load Data
    df = load_data("data/customer_churn.csv")

    # Step 2: Data Understanding
    dataset_overview(df)
    check_data_quality(df)

    # Step 3: Data Preprocessing
    df = preprocess_data(df)

    # Step 4: Exploratory Data Analysis (EDA)
    plot_churn_distribution(df)


if __name__ == "__main__":
    main()