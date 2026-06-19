# Student Performance AI

An AI/ML-based Flask web application that predicts a student's academic performance from academic input values and displays dataset insights through a dashboard.

## Project Overview

This project predicts a student's final grade and performance category using machine learning. It includes data preprocessing, model training, model evaluation, a responsive prediction interface, and a dashboard for dataset insights.

The web application accepts:

- Study Hours
- Attendance
- Assignments Completed
- Previous Marks

The output includes:

- Predicted Grade
- Performance Category: Excellent, Good, Average, or Needs Improvement

## Dataset Information

The project uses a student performance dataset stored at `data/student_data.csv`.

Dataset summary:

- Total records: 395
- Original columns: 33
- Target column: `G3`
- Average final marks: 10.42
- Average attendance: 74.06%

Attendance is derived from the dataset's `absences` column using:

```text
attendance = 100 - (absences * 5)
```

The selected model features are:

- `studytime`
- `failures`
- `absences`
- `G1`
- `G2`
- `Medu`
- `Fedu`
- `goout`
- `health`
- `Dalc`
- `Walc`

## Data Preprocessing

Preprocessing is implemented in `training/data_preprocessing.py`.

Steps performed:

- Data cleaning
- Missing value handling
- Duplicate removal
- Feature selection
- Data visualization
- Train-test split

Processed files are saved in `data/processed/`.

## Model Used

Two regression models were trained and compared:

- Linear Regression
- Decision Tree Regressor

Model evaluation results:

```text
Model                          Accuracy        MAE        MSE   R2 Score
------------------------------------------------------------------------
Linear Regression                0.3165     1.3831     4.6531     0.7731
Decision Tree Regressor          0.4051     1.1817     3.8888     0.8103
```

Best performing model:

```text
Decision Tree Regressor
```

The selected model is saved as `model/best_regression_model.pkl`.

## Dashboard

The dashboard includes:

- Total Records
- Average Marks
- Average Attendance
- Attendance Distribution
- Marks Distribution
- Feature Correlation Heatmap
- Performance Categories

Chart.js is used for the web dashboard charts, while Matplotlib and Seaborn are used for generated visualizations such as the heatmap.

## Installation Steps

1. Create and activate a virtual environment.

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

2. Install dependencies.

```powershell
pip install -r requirements.txt
```

3. Run data preprocessing.

```powershell
python training\data_preprocessing.py
```

4. Train and evaluate the models.

```powershell
python training\train_regression_models.py
```

5. Start the Flask app.

```powershell
python app.py
```

6. Open the app in a browser.

```text
http://127.0.0.1:5000/
```

Dashboard:

```text
http://127.0.0.1:5000/dashboard
```

## Screenshots

Prediction interface:

```text
http://127.0.0.1:5000/
```

Dashboard:

```text
http://127.0.0.1:5000/dashboard
```

Feature correlation heatmap:

![Feature Correlation Heatmap](static/visualizations/correlation_heatmap.png)

Marks distribution:

![Marks Distribution](static/visualizations/final_grade_distribution.png)

Feature correlation with final grade:

![Feature Target Correlation](static/visualizations/feature_target_correlation.png)

## Future Improvements

- Add a larger dataset with direct attendance and assignment completion columns.
- Add more models such as Random Forest, Gradient Boosting, and XGBoost.
- Add hyperparameter tuning with GridSearchCV.
- Store prediction history in a database.
- Add user authentication for teachers or administrators.
- Deploy the project online using Render, Railway, or PythonAnywhere.
