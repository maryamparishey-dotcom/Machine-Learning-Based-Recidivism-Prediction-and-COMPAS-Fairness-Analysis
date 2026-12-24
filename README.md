# ⚖️ Recidivism Predictor – Machine Learning & COMPAS Fairness Analysis

A machine learning-based web application that predicts recidivism outcomes using the ProPublica COMPAS dataset. The project also explores model performance, risk classification, and algorithmic fairness across racial groups.

## 📌 Project Overview

This project uses machine learning techniques to analyze historical criminal justice data and predict:

1. Two-year recidivism (re-offending).
2. Two-year violent recidivism.
3. COMPAS risk category (Low, Medium, High).
4. COMPAS decile score (1–10).

The application is built using **Python and Streamlit**, with interactive visualizations for exploring predictions, model performance, and fairness metrics.

## 🚀 Features

- **Recidivism Prediction:** Estimates the probability of re-offending within two years.
- **Violent Recidivism Prediction:** Estimates the probability of violent re-offending.
- **Risk Classification:** Predicts Low, Medium, or High risk categories.
- **COMPAS Decile Prediction:** Estimates a COMPAS decile score from 1 to 10.
- **Interactive Data Explorer:** Explore demographic information, charges, and recidivism outcomes.
- **Model Performance Analysis:** Evaluate models using AUC, Accuracy, F1-score, and R².
- **Fairness Audit:** Compare false positive rates, false negative rates, precision, and high-risk classification rates across racial groups.
- **What-if Analysis:** Explore how age and prior convictions affect model predictions.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Plotly
- Joblib
- Machine Learning

## 📂 Project Structure

```text
recidivism_predictor/
│
├── streamlit_app.py
├── train_models.py
├── data_utils.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   └── cox-violent-parsed_filt.csv
│
└── models/
    ├── recid.joblib
    ├── violent.joblib
    ├── decile.joblib
    ├── risk_level.joblib
    ├── recid_race.joblib
    ├── violent_race.joblib
    ├── report.json
    └── test_predictions.csv
```

## 📊 Dataset

This project uses the ProPublica COMPAS dataset:

**Dataset:** `cox-violent-parsed_filt.csv`

The dataset contains historical criminal justice screening information from Broward County, Florida (2013–2014).

It includes information such as:

- Age
- Sex
- Race
- Prior convictions
- Juvenile felony and misdemeanor counts
- Current charge information
- COMPAS scores
- Recidivism outcomes

The data is processed and cleaned using `data_utils.py`.

Original dataset and analysis:
https://github.com/propublica/compas-analysis

Please review the original dataset's terms before redistributing it.

## 🤖 Machine Learning Approach

The project uses the following models:

| Prediction Task | Algorithm |
|---|---|
| Recidivism Prediction | Logistic Regression |
| Violent Recidivism | Logistic Regression |
| Risk Classification | Logistic Regression |
| Decile Score Prediction | Ridge Regression |

### Model Training Pipeline

1. Data loading and cleaning.
2. Feature engineering.
3. Categorical feature encoding.
4. Numerical feature scaling.
5. Train-test splitting (75% training, 25% testing).
6. Five-fold cross-validation.
7. Threshold optimization using training data.
8. Model evaluation on held-out test data.
9. Model serialization using Joblib.

The training script also creates race-inclusive models for fairness comparisons.

## 📈 Model Evaluation

The project evaluates model performance using:

- ROC-AUC
- Accuracy
- F1-score
- Macro F1-score
- R² Score
- Mean Absolute Error (MAE)
- Confusion Matrix
- ROC Curves

Performance results are stored in `models/report.json`.

## ⚖️ Fairness Analysis

An important part of this project is investigating algorithmic bias in recidivism prediction.

The fairness audit compares:

- COMPAS predictions.
- Our machine learning model without race as an input.
- Our machine learning model with race as an input.

Fairness metrics include:

- False Positive Rate (FPR)
- False Negative Rate (FNR)
- Precision (Positive Predictive Value)
- Percentage classified as high risk

The goal is to demonstrate how predictive performance and fairness can differ across demographic groups.

## 💻 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/recidivism-predictor.git
```

### 2. Navigate to the project directory

```bash
cd recidivism-predictor
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

Linux / macOS:

```bash
source venv/bin/activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit application

```bash
streamlit run streamlit_app.py
```

The application will open in your browser.

## 🔄 Retraining the Models

To train the machine learning models again, execute:

```bash
python train_models.py
```

This generates the trained model files and evaluation reports inside the `models/` directory.

## ⚠️ Important Disclaimer

This project is developed for educational and research purposes only.

Recidivism predictions are inherently uncertain and can reflect historical policing and criminal justice biases.

The models are not sufficiently reliable or appropriate for real-world legal, sentencing, bail, parole, or other decisions affecting individuals.

**This application must never be used to make actual decisions about a person's freedom or legal status.**

## 👨‍💻 Author

**Your Name**

GitHub: https://github.com/maryamparishey-dotcom

---

⭐ If you find this project interesting, consider giving the repository a star!
