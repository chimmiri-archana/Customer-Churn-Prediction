import os
import matplotlib.pyplot as plt
import seaborn as sns


def plot_churn_distribution(df):
    """
    Plot the distribution of customer churn.
    """

    os.makedirs("images", exist_ok=True)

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

    print(" Churn distribution plot saved successfully.")