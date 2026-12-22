import json
from decimal import Decimal, InvalidOperation

import joblib
import pandas as pd
import sklearn
from flask import Flask, render_template, request

from metrics import getScores
from preprocessing import inputs, root, results

app = Flask(__name__)
if sklearn.__version__ != "1.7.2":
    raise RuntimeError("Install requirements.txt before running the app (scikit-learn 1.7.2 is required).")
model = joblib.load(root / "models/trainedModel.joblib")
choice = json.loads((results / "selection.json").read_text(encoding="utf-8"))
limits = pd.read_csv(results / "trainingData.csv", index_col=0)
examples = {"regular": [2, 0, 32, 1, 3240, 53, 27, 21, 3, 1],
            "low": [1, 0, 36, 0, 216, 4, 2, 3, 3, 1]}

labels = ["Failed calls", "Complaint", "Months subscribed", "Charge band",
          "Call time in seconds", "Calls", "Text messages", "Different numbers called",
          "Age group", "Tariff plan"]
options = {1: {0: "No", 1: "Yes"}, 8: {1: "1 - Youngest", 2: "2", 3: "3", 4: "4", 5: "5 - Oldest"},
           9: {1: "Pay as you go", 2: "Contract"}}


def readForm(form):
    values = []
    for i, label in enumerate(labels):
        try:
            raw = form.get(str(i), "").strip()
            if "_" in raw:
                raise InvalidOperation
            value = Decimal(raw)
            if not value.is_finite() or value != value.to_integral_value():
                raise InvalidOperation
        except InvalidOperation:
            raise ValueError(f"Enter a whole number for {label.lower()}.") from None
        if i in options and value not in options[i]:
            raise ValueError(f"Choose a valid option for {label.lower()}.")
        if value < 0 or value > 10000000 or (i == 3 and value > 10):
            raise ValueError(f"Check the value for {label.lower()}.")
        values.append(int(value))
    return values


@app.route("/", methods=["GET", "POST"])
def home():
    example = request.args.get("example", "low")
    values = examples.get(example, examples["low"])
    error = None
    if request.method == "POST":
        example = None
        try:
            values = readForm(request.form)
        except ValueError as problem:
            error = str(problem)
            values = [request.form.get(str(i), "") for i in range(len(inputs))]
    score = None
    outside = []
    if not error:
        row = pd.DataFrame([values], columns=inputs)
        score = float(getScores(model, row)[0])
        outside = [labels[i] for i, name in enumerate(inputs)
                   if not limits.loc[name, "min"] <= values[i] <= limits.loc[name, "max"]]
    return render_template("index.html", labels=labels, values=values, example=example,
                           options=options, error=error, score=score, outside=outside,
                           choice=choice, page="predict"), 400 if error else 200


@app.get("/results")
def showResults():
    table = pd.read_csv(results / "test.csv")
    winner = table.loc[table.model == choice["model"]].iloc[0]
    costs = pd.read_csv(results / "costs.csv")
    costs = costs.loc[costs.model == choice["model"]]
    stress = pd.read_csv(results / "robustness.csv")
    return render_template("results.html", rows=table.to_dict("records"), winner=winner,
                           stress=stress.to_dict("records"),
                           costs=costs.to_dict("records"), choice=choice, page="results")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5055, debug=False)
