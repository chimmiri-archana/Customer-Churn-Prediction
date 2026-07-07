import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# Create images folder if it doesn't exist
os.makedirs("images", exist_ok=True)


def plot_churn_distribution(df):
    """
    Plot the distribution of customer churn.
    """

    plt.figure(figsize=(6, 4))

    sns.countplot(
        data=df,
        x="Churn",
        hue="Churn",
        palette="Set2",
        legend=False
    )

    plt.title("Customer Churn Distribution")
    plt.xlabel("Churn")
    plt.ylabel("Number of Customers")

    plt.savefig("images/churn_distribution.png")
    plt.show()

    print("Churn Distribution saved.")


def plot_gender_vs_churn(df):
    """
    Plot Gender vs Churn.
    """

    plt.figure(figsize=(6, 4))

    sns.countplot(
        data=df,
        x="gender",
        hue="Churn",
        palette="Set2"
    )

    plt.title("Gender vs Churn")
    plt.xlabel("Gender")
    plt.ylabel("Count")

    plt.savefig("images/gender_vs_churn.png")
    plt.show()

    print("Gender vs Churn saved.")


def plot_contract_vs_churn(df):
    """
    Plot Contract Type vs Churn.
    """

    plt.figure(figsize=(8, 5))

    sns.countplot(
        data=df,
        x="Contract",
        hue="Churn",
        palette="Set2"
    )

    plt.xticks(rotation=15)

    plt.title("Contract Type vs Churn")
    plt.xlabel("Contract Type")
    plt.ylabel("Count")

    plt.savefig("images/contract_vs_churn.png")
    plt.show()

    print(" Contract vs Churn saved.")


def plot_internet_service(df):
    """
    Plot Internet Service vs Churn.
    """

    plt.figure(figsize=(7, 5))

    sns.countplot(
        data=df,
        x="InternetService",
        hue="Churn",
        palette="Set2"
    )

    plt.title("Internet Service vs Churn")
    plt.xlabel("Internet Service")
    plt.ylabel("Count")

    plt.savefig("images/internet_service.png")
    plt.show()

    print(" Internet Service vs Churn saved.")


def plot_payment_method(df):
    """
    Plot Payment Method vs Churn.
    """

    plt.figure(figsize=(10, 5))

    sns.countplot(
        data=df,
        x="PaymentMethod",
        hue="Churn",
        palette="Set2"
    )

    plt.xticks(rotation=25)

    plt.title("Payment Method vs Churn")
    plt.xlabel("Payment Method")
    plt.ylabel("Count")

    plt.savefig("images/payment_method.png")
    plt.show()

    print(" Payment Method vs Churn saved.")


def plot_monthly_charges(df):
    """
    Plot Monthly Charges distribution.
    """

    plt.figure(figsize=(7, 5))

    sns.histplot(
        data=df,
        x="MonthlyCharges",
        bins=30,
        kde=True,
        color="steelblue"
    )

    plt.title("Monthly Charges Distribution")
    plt.xlabel("Monthly Charges")

    plt.savefig("images/monthly_charges.png")
    plt.show()

    print(" Monthly Charges Distribution saved.")


def plot_tenure(df):
    """
    Plot Customer Tenure distribution.
    """

    plt.figure(figsize=(7, 5))

    sns.histplot(
        data=df,
        x="tenure",
        bins=30,
        kde=True,
        color="orange"
    )

    plt.title("Customer Tenure Distribution")
    plt.xlabel("Tenure (Months)")

    plt.savefig("images/tenure_distribution.png")
    plt.show()

    print(" Tenure Distribution saved.")


def plot_correlation_heatmap(df):
    """
    Plot correlation heatmap of numerical features.
    """

    numeric_df = df.select_dtypes(include=np.number)

    plt.figure(figsize=(10, 8))

    sns.heatmap(
        numeric_df.corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )

    plt.title("Correlation Heatmap")

    plt.savefig("images/correlation_heatmap.png")
    plt.show()

    print(" Correlation Heatmap saved.")