import json
import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from preprocessing import (describeData, inputs, makePipeline, readData,
                           results, root, seed, splitData)
from experiments import compareInputs, verifyKnn
from metrics import chooseThreshold, getMetrics, missCost


def getModels():
    return {
        "Baseline": (DummyClassifier(strategy="most_frequent"), False, {}),
        "KNN": (KNeighborsClassifier(), True, {"n_neighbors": [1, 3, 5, 9, 15, 31]}),
        "Naive Bayes": (GaussianNB(), True, {"var_smoothing": [1e-9, 0.001, 0.1]}),
        "Decision Tree": (DecisionTreeClassifier(criterion="gini", random_state=seed),
                          False, {"max_depth": [1, 2, 4, 6, 8, 12, None]}),
        "Random Forest": (RandomForestClassifier(n_estimators=150, random_state=seed),
                          False, {"max_depth": [6, 12, None], "min_samples_leaf": [1, 3]}),
        "Logistic Regression": (LogisticRegression(max_iter=2000), True,
                                {"C": [0.01, 0.1, 1, 10]}),
        "SVM": (SVC(kernel="rbf"), True, {"C": [0.1, 1, 10, 100]})
    }


def tuneModel(name, model, scale, settings, xTrain, yTrain, folds):
    pipeline = makePipeline(model, scale)
    grid = {"model__" + key: values for key, values in settings.items()}
    search = GridSearchCV(pipeline, grid, scoring={"auc": "roc_auc", "f1": "f1"},
                          refit="auc", cv=folds, return_train_score=True, error_score="raise")
    search.fit(xTrain, yTrain)
    scores = search.cv_results_
    log = []
    for i, params in enumerate(scores["params"]):
        log.append({"model": name, "parameters": str(params).replace("model__", ""),
                    "trainAuc": scores["mean_train_auc"][i],
                    "validAuc": scores["mean_test_auc"][i],
                    "sdAuc": scores["std_test_auc"][i],
                    "trainF1": scores["mean_train_f1"][i],
                    "validF1": scores["mean_test_f1"][i],
                    "selected": i == search.best_index_})
    return search.best_estimator_, log


def getValidationScores(pipeline, xTrain, yTrain, folds):
    if hasattr(pipeline, "predict_proba"):
        return cross_val_predict(pipeline, xTrain, yTrain, cv=folds,
                                 method="predict_proba")[:, 1]
    return cross_val_predict(pipeline, xTrain, yTrain, cv=folds, method="decision_function")


def trainModels(train, folds):
    xTrain = train[inputs]
    yTrain = train.Churn
    log, comparison, costs = [], [], []
    pipelines = {}
    validation = pd.DataFrame({"actual": yTrain})
    for name, (model, scale, settings) in getModels().items():
        fitted, trials = tuneModel(name, model, scale, settings, xTrain, yTrain, folds)
        log.extend(trials)
        pipelines[name] = fitted
        scores = getValidationScores(fitted, xTrain, yTrain, folds)
        validation[name] = scores
        default = 0.5 if hasattr(fitted, "predict_proba") else 0.0

        for ratio in [1, 2, 5, 10]:
            if name == "Baseline":
                cutoff = default
            else:
                cutoff, _ = chooseThreshold(yTrain, scores, ratio)
            row = getMetrics(yTrain, scores, cutoff)
            costs.append({"model": name, "missCost": ratio, "cutoff": cutoff,
                          "fp": row["fp"], "fn": row["fn"], "cost": row["fp"] + ratio * row["fn"]})
            if ratio == missCost:
                comparison.append({"model": name, "cutoff": cutoff, "default": default,
                                   "defaultCost": getMetrics(yTrain, scores, default)["cost"], **row})
        print(name, "validation cost", comparison[-1]["cost"], flush=True)

    best = min(comparison[1:], key=lambda r: (r["cost"], r["fn"], -r["auc"]))
    pd.DataFrame(log).to_csv(results / "experiments.csv", index=False)
    pd.DataFrame(comparison).to_csv(results / "validation.csv", index=False)
    pd.DataFrame(costs).to_csv(results / "costs.csv", index=False)
    validation.to_csv(results / "validationScores.csv", index_label="rowId")
    choice = {"model": best["model"], "cutoff": best["cutoff"],
              "missCost": missCost, "features": inputs, "seed": seed}
    (results / "selection.json").write_text(json.dumps(choice, indent=2), encoding="utf-8")
    joblib.dump(pipelines[best["model"]], root / "models/trainedModel.joblib", compress=3)
    return pipelines, comparison, choice


def runTraining():
    train, test, folds = splitData(readData())
    describeData(train, test, folds)
    compareInputs(train, folds)
    verifyKnn(train, folds)
    pipelines, comparison, choice = trainModels(train, folds)
    print("Selected on validation data", choice["model"], choice["cutoff"])
    return train, test, pipelines, comparison, choice


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        runTraining()
