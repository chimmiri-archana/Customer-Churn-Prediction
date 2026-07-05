import pandas as pd


def load_data(file_path):
    """
    Load the customer churn dataset.

    Args:
        file_path (str): Path to the CSV file.

    Returns:
        pandas.DataFrame: Loaded dataset.
    """

    df = pd.read_csv(file_path)
    return df