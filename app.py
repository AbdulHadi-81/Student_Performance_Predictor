from flask import Flask, render_template, request
import pickle
import numpy as np
import os

app = Flask(__name__)

reg_model = pickle.load(open(os.path.join("model", "regression_model.pkl"), "rb"))
clf_model = pickle.load(open(os.path.join("model", "classification_model.pkl"), "rb"))
features = pickle.load(open(os.path.join("model", "features.pkl"), "rb"))

@app.route("/")
def home():
    return render_template("index.html", features=features)

@app.route("/predict", methods=["POST"])
def predict():
    input_data = []

    for feature in features:
        value = request.form.get(feature)

        if value is None or value == "":
            input_data.append(0)
        else:
            try:
                input_data.append(float(value))
            except:
                input_data.append(0)

    final_input = np.array([input_data])

    score = reg_model.predict(final_input)[0]
    category = clf_model.predict(final_input)[0]

    if category == 0:
        label = "Low Performance"
    elif category == 1:
        label = "Medium Performance"
    else:
        label = "High Performance"

    return render_template("result.html", score=round(score, 2), label=label)

if __name__ == "__main__":
    app.run(debug=True)