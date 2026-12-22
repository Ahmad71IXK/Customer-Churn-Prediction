import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits

from preprocessing import inputs, results, seed
from training import runTraining
from metrics import getMetrics, getScores


def makeCopies(xTrain, xTest):
    random = np.random.default_rng(seed)
    missing = xTest.mask(random.random(xTest.shape) < 0.15)

    noisy = xTest.copy()
    for column in ["Call Failure", "Seconds of Use", "Frequency of use", "Frequency of SMS"]:
        noise = random.normal(0, 0.10 * xTrain[column].std(), len(xTest))
        noisy[column] = (noisy[column] + noise).round().clip(lower=0)

    shifted = xTest.copy()
    for column in ["Seconds of Use", "Frequency of use", "Distinct Called Numbers"]:
        shifted[column] = (shifted[column] * 0.5).round()

    return {"Original": xTest.copy(), "15% missing": missing,
            "Usage noise": noisy, "Half call activity": shifted}


def evaluate(train, test, pipelines, comparison, choice):
    xTest = test[inputs]
    yTest = test.Churn
    scores = pd.DataFrame({"actual": yTest})
    rows = []
    for row in comparison:
        name = row["model"]
        scores[name] = getScores(pipelines[name], xTest)
        default = getMetrics(yTest, scores[name], row["default"])
        rows.append({"model": name, "cutoff": row["cutoff"], "defaultCost": default["cost"],
                     **getMetrics(yTest, scores[name], row["cutoff"])})
    table = pd.DataFrame(rows)
    table.to_csv(results / "test.csv", index=False)
    scores.to_csv(results / "testScores.csv", index_label="rowId")
    print(table.round(4).to_string(index=False))

    name = choice["model"]
    cutoff = choice["cutoff"]
    prediction = (scores[name] >= cutoff).astype(int)
    cases = xTest.copy()
    cases["actual"] = yTest
    cases["score"] = scores[name]
    cases["prediction"] = prediction
    errors = cases.loc[yTest != prediction].sort_values("score")
    errors.to_csv(results / "errors.csv", index_label="rowId")
    stress = []
    for case, copy in makeCopies(train[inputs], xTest).items():
        values = getScores(pipelines[name], copy)
        changed = (prediction != (values >= cutoff)).sum()
        stress.append({"case": case, "changed": changed, "empty": copy.isna().sum().sum(),
                       **getMetrics(yTest, values, cutoff)})
    stress = pd.DataFrame(stress)
    stress.to_csv(results / "robustness.csv", index=False)
    print(stress.round(4).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        evaluate(*runTraining())
