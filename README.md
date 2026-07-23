# Customer Churn Prediction

## Overview

This project predicts whether a customer is likely to leave a telecom company using Machine Learning. It analyzes customer information such as contract type, internet service, monthly charges, tenure, and payment method to predict customer churn.

A Streamlit dashboard is included to make predictions and visualize the dataset.

---

## Features

- Customer churn prediction
- Interactive Streamlit dashboard
- Data preprocessing
- Exploratory Data Analysis (EDA)
- Multiple Machine Learning models
- Automatic best model selection
- Business recommendations
- Model comparison
- Feature importance analysis

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

---

## Machine Learning Models

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting

Random Forest was selected as the final model because it achieved the highest accuracy.

---

## Project Structure

```
Customer-Churn-Prediction/
│
├── data/
├── images/
├── models/
├── results/
├── src/
├── app.py
├── main.py
├── test_prediction.py
├── requirements.txt
└── README.md
```

---

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/chimmiri-archana/Customer-Churn-Prediction.git
```

### 2. Open the project

```bash
cd Customer-Churn-Prediction
```

### 3. Install the required libraries

```bash
pip install -r requirements.txt
```

### 4. Train the models

```bash
python main.py
```

### 5. Launch the dashboard

```bash
streamlit run app.py
```

---

## Dataset

The project uses the Telco Customer Churn dataset containing customer demographic information, services, billing details, and churn status.

---

## Results

- Best Model: Random Forest
- Accuracy: Approximately 80%
- Interactive prediction dashboard
- Business insights and recommendations
- EDA visualizations

---

## Future Improvements

- Deploy the application online
- Improve dashboard UI
- Add more customer features
- Experiment with additional Machine Learning algorithms

---

## Author

**Archana Chimmiri**

GitHub:
https://github.com/chimmiri-archana