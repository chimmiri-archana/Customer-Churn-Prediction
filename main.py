from src.data_loader import load_data


def main():
    df = load_data("data/customer_churn.csv")

    print("\nDataset Loaded Successfully!\n")

    print(df.head())


if __name__ == "__main__":
    main()