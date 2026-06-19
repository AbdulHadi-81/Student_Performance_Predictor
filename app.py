import os
import pickle

import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

MODEL_PATH = os.path.join("model", "best_regression_model.pkl")
FEATURES_PATH = os.path.join("model", "regression_features.pkl")
DATASET_PATH = os.path.join("data", "student_data.csv")

reg_model = pickle.load(open(MODEL_PATH, "rb"))
features = pickle.load(open(FEATURES_PATH, "rb"))


def safe_float(value, default=0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def convert_study_hours_to_studytime(study_hours):
    if study_hours <= 2:
        return 1
    if study_hours <= 4:
        return 2
    if study_hours <= 6:
        return 3
    return 4


def convert_previous_marks(previous_marks):
    # The dataset grades are on a 0-20 scale. If the user enters marks out of
    # 100, convert them to match the model's training scale.
    if previous_marks > 20:
        return previous_marks / 5
    return previous_marks


def get_performance_category(score):
    if score >= 16:
        return "Excellent"
    if score >= 12:
        return "Good"
    if score >= 8:
        return "Average"
    return "Needs Improvement"


def build_histogram(values, bins):
    labels = []
    counts = []

    for start, end in zip(bins[:-1], bins[1:]):
        labels.append(f"{start}-{end}")
        count = values[(values >= start) & (values < end)].shape[0]
        counts.append(int(count))

    counts[-1] += int(values[values == bins[-1]].shape[0])
    return {"labels": labels, "counts": counts}


def get_dashboard_data():
    df = pd.read_csv(DATASET_PATH)
    attendance = (100 - (df["absences"] * 5)).clip(lower=0, upper=100)
    categories = df["G3"].apply(get_performance_category)
    category_counts = categories.value_counts().reindex(
        ["Excellent", "Good", "Average", "Needs Improvement"],
        fill_value=0,
    )

    return {
        "total_records": int(len(df)),
        "average_marks": round(float(df["G3"].mean()), 2),
        "average_attendance": round(float(attendance.mean()), 2),
        "attendance_chart": build_histogram(attendance, [0, 20, 40, 60, 80, 100]),
        "marks_chart": build_histogram(df["G3"], [0, 5, 10, 15, 20]),
        "category_chart": {
            "labels": category_counts.index.tolist(),
            "counts": [int(value) for value in category_counts.values],
        },
    }


def build_model_input(study_hours, attendance, assignments_completed, previous_marks):
    previous_grade = convert_previous_marks(previous_marks)

    values = {
        "studytime": convert_study_hours_to_studytime(study_hours),
        "failures": 0 if assignments_completed >= 75 else 1 if assignments_completed >= 50 else 2,
        "absences": round(max(0, 100 - attendance) / 5),
        "G1": previous_grade,
        "G2": previous_grade,
        "Medu": 3,
        "Fedu": 3,
        "goout": 3,
        "health": 4,
        "Dalc": 1,
        "Walc": 1,
    }

    model_input = [[values.get(feature, 0) for feature in features]]
    return pd.DataFrame(model_input, columns=features)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html", dashboard=get_dashboard_data())


@app.route("/predict", methods=["POST"])
def predict():
    study_hours = safe_float(request.form.get("study_hours"))
    attendance = safe_float(request.form.get("attendance"))
    assignments_completed = safe_float(request.form.get("assignments_completed"))
    previous_marks = safe_float(request.form.get("previous_marks"))

    final_input = build_model_input(
        study_hours,
        attendance,
        assignments_completed,
        previous_marks,
    )

    predicted_grade = reg_model.predict(final_input)[0]
    predicted_grade = max(0, min(20, predicted_grade))
    category = get_performance_category(predicted_grade)

    return render_template(
        "result.html",
        predicted_grade=round(predicted_grade, 2),
        category=category,
        study_hours=study_hours,
        attendance=attendance,
        assignments_completed=assignments_completed,
        previous_marks=previous_marks,
    )

if __name__ == "__main__":
    app.run(debug=True)
