<div align="center">

# 💼 Employee Salary Prediction

**An end-to-end regression project: exploratory analysis, model comparison and a Flask web app.**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.x-000000?logo=flask&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-Data-150458?logo=pandas&logoColor=white)

<img src="images/app_screenshot.png" alt="Employee Salary Predictor web app" width="750">

</div>

> [!IMPORTANT]
> **This model is not suitable for real salary decisions.** Every model tested has a negative R² on this dataset: age and hire year carry no usable signal about salary. The project demonstrates the ML workflow and deployment, not accurate prediction.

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

Notebook results on a single 80/20 split (`random_state=42`), with a mean-only baseline added for reference:

| Model | MAE | R² |
|---|---:|---:|
| K-Nearest Neighbours | 16,117 | -0.183 |
| Random Forest | 16,340 | -0.237 |
| Ridge | 17,445 | -0.396 |
| Lasso | 17,445 | -0.397 |
| Linear Regression | 17,445 | -0.397 |
| Polynomial (degree 2) | 17,090 | -0.453 |
| Gradient Boosting | 17,642 | -0.649 |
| SVR (RBF) | 19,199 | -0.693 |
| *Baseline: predict the training mean* | *17,421* | *-0.394* |

KNN scores best on this split, but the advantage does not hold up. Under repeated 5-fold cross-validation (20 repeats):

| Model | Mean MAE | Mean R² |
|---|---:|---:|
| Baseline (mean) | **17,050** | **-0.084** |
| K-Nearest Neighbours | 17,760 | -0.243 |

**Conclusion:** KNN does worse than always predicting the average salary.

<details>
<summary><b>View charts</b></summary>

### Model comparison
![Model comparison](images/model_comparison.png)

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

## ⚠️ Limitations

- Only two features are used; `Position` is ignored.
- 100 rows is too few for stable estimates.
- The model is selected and scored on the same test set, so the reported score is optimistic.
- Age is a protected characteristic in many jurisdictions and should not drive real pay decisions.

## 🛣️ Roadmap

- [ ] Obtain a larger, documented dataset with experience, role, education and location
- [ ] One-hot encode `Position`
- [ ] Select models by cross-validation against a `DummyRegressor` baseline
- [ ] Pin dependency versions
- [ ] Add automated tests and deploy

## 👤 Author

**Ritwik Suneliya** · [GitHub](https://github.com/Ritwik722)
