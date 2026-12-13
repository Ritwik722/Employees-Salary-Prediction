<div align="center">

# 💼 Employee Salary Prediction

**An end-to-end regression project: exploratory analysis, model comparison and a Flask web app.**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.x-000000?logo=flask&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-Data-150458?logo=pandas&logoColor=white)

<img src="images/app_screenshot.png" alt="Employee Salary Predictor web app" width="750">

</div>

## ✨ Features

- Exploratory data analysis: missing values, summary statistics, outliers and correlations
- Comparison of regression models on MAE and R²
- Reusable training script with input validation and median imputation inside a `Pipeline`
- Flask REST API with input validation and a health check
- Responsive web interface
- Automatic training on startup when no saved model exists

## 📊 Dataset

`data/employee_data.csv` has 100 rows, with no missing values or duplicates.

| Column | Description | Used as |
|---|---|---|
| `Employee_ID` | Row identifier | Not used |
| `Position` | Job title (8 categories) | Not used |
| `Age` | Employee age (22 to 59) | Feature |
| `Hire_Year` | Year of hiring (2000 to 2023) | Feature |
| `Salary` | Salary, currency unspecified | Target |

**Data quality note:** if `Age` is the age in 2026, 23 rows imply the person was hired before turning 18. The data appears synthetic or inconsistent.

## 📈 Results

Model comparison on a single 80/20 holdout split (`random_state=42`). The baseline predicts the mean salary of the training set:

| Model | MAE | R² |
|---|---:|---:|
| K-Nearest Neighbours | **16,117** | **-0.183** |
| Random Forest | 16,340 | -0.237 |
| Polynomial (degree 2) | 17,090 | -0.453 |
| Ridge | 17,445 | -0.396 |
| Lasso | 17,445 | -0.397 |
| Linear Regression | 17,445 | -0.397 |
| Baseline: training mean | 17,421 | -0.394 |
| Gradient Boosting | 17,642 | -0.649 |
| SVR (RBF) | 19,199 | -0.693 |

KNN has the lowest holdout MAE, but the advantage does not hold up under repeated 5-fold cross-validation (20 repeats, `random_state=42`):

| Model | Mean CV MAE |
|---|---:|
| Baseline (mean) | **17,050** |
| K-Nearest Neighbours | 17,760 |

**Conclusion:** The holdout split favours KNN, while repeated cross-validation shows that predicting the mean salary performs better. These results indicate that the available features do not reliably predict salary.

<details>
<summary><b>View charts</b></summary>

### Actual vs predicted (KNN)
![Actual vs predicted](images/actual_vs_predicted.png)

### Correlation heatmap
![Correlation heatmap](images/correlation_heatmap.png)

### Outlier boxplot
![Boxplot](images/boxplot_outliers.png)

</details>

## 🚀 Quick start

```bash
git clone https://github.com/Ritwik722/Employees-Salary-Prediction.git
cd Employees-Salary-Prediction

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Remove the bundled model so it is retrained with your library versions
rm models/employee_salary_model.joblib        # Windows: del models\employee_salary_model.joblib

python app.py
```

Open <http://127.0.0.1:5000>.

The bundled model was saved with scikit-learn 1.6.1 and fails at prediction time on newer releases such as 1.10.0. The app retrains it automatically once the file is removed.

## 🔌 API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Web interface |
| `GET` | `/api/health` | Model status and metrics |
| `POST` | `/api/predict` | Salary estimate |

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"Age": 28, "Hire_Year": 2021}'
```

```json
{"currency": "dataset units", "predicted_salary": 57737.6}
```

## 🗂️ Project structure

```text
├── Notebooks/Employees_Salary_Prediction.ipynb   # EDA and model comparison
├── data/employee_data.csv                        # Dataset
├── images/                                       # Charts and screenshot
├── models/                                       # Saved model
├── static/                                       # CSS and JavaScript
├── templates/index.html                          # Web page
├── app.py                                        # Flask app
├── train_model.py                                # Training logic (called by app.py)
└── requirements.txt
```

The notebook was written for Google Colab; change `/content/employee_data.csv` to `../data/employee_data.csv` to run it locally.

## 🛣️ Roadmap

- [ ] Obtain a larger, documented dataset with experience, role, education and location
- [ ] One-hot encode `Position`
- [ ] Select models by cross-validation against a `DummyRegressor` baseline
- [ ] Pin dependency versions
- [ ] Add automated tests and deploy

## 👤 Author

**Ritwik Suneliya** · [GitHub](https://github.com/Ritwik722)
