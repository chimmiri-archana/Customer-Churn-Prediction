import os
import pandas as pd


def generate_business_insights(df):

    os.makedirs("results", exist_ok=True)

    print("\n")
    print("=" * 60)
    print("BUSINESS INSIGHTS")
    print("=" * 60)

    contract = (
        df.groupby("Contract")["Churn"]
        .apply(lambda x: (x == "Yes").mean())
        .sort_values(ascending=False)
    )

    internet = (
        df.groupby("InternetService")["Churn"]
        .apply(lambda x: (x == "Yes").mean())
        .sort_values(ascending=False)
    )

    payment = (
        df.groupby("PaymentMethod")["Churn"]
        .apply(lambda x: (x == "Yes").mean())
        .sort_values(ascending=False)
    )

    insights = {
        "Highest Churn Contract":
            contract.index[0],

        "Highest Churn Internet Service":
            internet.index[0],

        "Highest Churn Payment Method":
            payment.index[0],

        "Average Monthly Charges":
            round(df["MonthlyCharges"].mean(), 2),

        "Average Customer Tenure":
            round(df["tenure"].mean(), 2)
    }

    insights_df = pd.DataFrame(
        insights.items(),
        columns=[
            "Metric",
            "Value"
        ]
    )

    insights_df.to_csv(
        "results/business_insights.csv",
        index=False
    )

    for key, value in insights.items():
        print(f"{key} : {value}")

    print("\n")
    print("=" * 60)
    print("BUSINESS RECOMMENDATIONS")
    print("=" * 60)

    print("✔ Give discounts for Month-to-Month customers.")
    print("✔ Improve Fiber Optic customer support.")
    print("✔ Encourage One-Year and Two-Year contracts.")
    print("✔ Reward long-tenure customers.")
    print("✔ Target high monthly charge customers with retention offers.")