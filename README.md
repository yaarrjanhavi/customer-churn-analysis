# Telecom Customer Churn Analysis

Customer churn prediction and analysis for a telecom dataset using Python, machine learning, and a Streamlit web app.

## Project Overview

This project predicts whether a telecom customer is likely to **churn** based on demographic, geographic, and service-related features such as tenure, contract type, internet service, and total revenue. It follows a complete data science workflow: data preprocessing, exploratory data analysis (EDA), model training, evaluation, and deployment as an interactive web app. [file:1]

## Features

- Data cleaning (missing values, type conversion) and feature preprocessing.
- EDA: churn distribution, numerical feature vs churn plots, and feature importance.
- Classification model using a `scikit-learn` pipeline (Random Forest). [file:1]
- Saved model pipeline for reuse (`models/churn_model_pipeline.pkl`).
- Streamlit app to input customer details and get churn probability in real time.

## Project Structure
```
customer-churn-project/
├── data/
│ └── telecom_customer_churn.csv
├── deploy/
│ └── app.py # Streamlit app
├── models/
│ ├── churn_model.pkl
│ └── churn_model_pipeline.pkl
├── notebooks/
│ └── churn_analysis.ipynb # Main analysis notebook
├── requirements.txt
└── README.md
```

## Tech Stack

- Python 3.x
- pandas, NumPy, matplotlib, seaborn
- scikit-learn (classification, pipelines) [file:1]
- Streamlit (web app UI)

## Getting Started

### 1. Clone the repository
```
git clone https://github.com/yaarrjanhavi/customer-churn-analysis.git
cd customer-churn-analysis
```

### 2. Create and activate a virtual environment
```
python -m venv .venv

Windows
.venv\Scripts\activate

macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies
```
pip install -r requirements.txt
```

### 4. Run the notebook
```
jupyter notebook notebooks/churn_analysis.ipynb
```

The notebook walks through preprocessing, EDA, model training, and saving the trained pipeline to `models/churn_model_pipeline.pkl`. [file:1]

### 5. Run the Streamlit app
```
streamlit run deploy/app.py
```

Open the local URL shown in the terminal and fill in customer attributes to get a churn prediction.

## Model

The current version uses a `RandomForestClassifier` inside a `scikit-learn` `Pipeline` that combines:

- Standard scaling for numeric features.
- One-hot encoding for categorical features.
- Random forest for classification. [file:1]

Evaluation is reported with accuracy, precision, recall, F1-score, and a confusion matrix.

## Possible Improvements

- Hyperparameter tuning (GridSearchCV/RandomizedSearchCV).
- Additional models (XGBoost, Gradient Boosting) for comparison.
- Better handling of class imbalance and calibration of predicted probabilities.
- More detailed business recommendations based on EDA and feature importance. [file:1]

## License

This project is for learning and portfolio purposes. Adapt or extend it as needed.
