import numpy as np
import pandas as pd
from sklearn.model_selection import cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from models.knn import predictKnn, getWeights
from preprocessing import makePipeline, inputs, results


def compareInputs(train, folds):
    xTrain = train[inputs]
    yTrain = train.Churn
    full = train.drop(columns="Churn")
    knn = KNeighborsClassifier(n_neighbors=5)
    svm = SVC(C=1)
    trials = [
        ("KNN", "Raw 10", xTrain, False, False, knn),
        ("KNN", "Scaled 10", xTrain, True, False, knn),
        ("KNN", "PCA 95%", xTrain, True, True, knn),
        ("KNN", "Scaled 13", full, True, False, knn),
        ("SVM", "Raw 10", xTrain, False, False, svm),
        ("SVM", "Scaled 10", xTrain, True, False, svm),
        ("SVM", "PCA 95%", xTrain, True, True, svm),
        ("SVM", "Scaled 13", full, True, False, svm)]
    rows = []
    for name, setting, data, scale, usePca, model in trials:
        pipeline = makePipeline(model, scale, usePca)
        scores = cross_validate(pipeline, data, yTrain, cv=folds,
                                scoring=["f1", "roc_auc"], return_estimator=True,
                                error_score="raise")
        for i, fitted in enumerate(scores["estimator"]):
            size = fitted["pca"].n_components_ if usePca else data.shape[1]
            rows.append({"model": name, "setting": setting, "fold": i + 1,
                         "columns": size, "f1": scores["test_f1"][i],
                         "auc": scores["test_roc_auc"][i]})
    data = pd.DataFrame(rows)
    data.to_csv(results / "inputFolds.csv", index=False)
    means = data.groupby(["model", "setting"], sort=False)[["columns", "f1", "auc"]].mean()
    means.to_csv(results / "inputs.csv")
    print(means.round(4))


def squaredWeights(distances):
    return np.array([getWeights(row) for row in distances])


def verifyKnn(train, folds):
    rows = []
    for number, (fit, valid) in enumerate(folds, start=1):
        pipeline = makePipeline(KNeighborsClassifier())[:-1]
        xFit = pipeline.fit_transform(train.iloc[fit][inputs])
        xValid = pipeline.transform(train.iloc[valid][inputs])
        yFit = train.Churn.to_numpy()[fit]
        ties = []
        for row in xValid:
            distances = np.sort(np.linalg.norm(xFit - row, axis=1))
            ties.append(np.isclose(distances[4], distances[5], atol=1e-10, rtol=1e-10))
        for weighted in [False, True]:
            weights = squaredWeights if weighted else "uniform"
            reference = KNeighborsClassifier(n_neighbors=5, algorithm="brute",
                                             metric="euclidean", weights=weights)
            reference.fit(xFit, yFit)
            expected = reference.predict(xValid)
            actual = predictKnn(xFit, yFit, xValid, 5, weighted)
            for i, index in enumerate(train.index[valid]):
                rows.append({"fold": number, "rowId": index, "weighted": weighted,
                             "numpy": actual[i], "sklearn": expected[i],
                             "tieAtK": ties[i], "match": actual[i] == expected[i]})
    data = pd.DataFrame(rows)
    data.to_csv(results / "knnCheck.csv", index=False)
    assert data.loc[~data.tieAtK, "match"].all(), "Unexpected KNN disagreement"
    print("KNN checks", data.groupby("weighted").match.agg(["sum", "count"]))
