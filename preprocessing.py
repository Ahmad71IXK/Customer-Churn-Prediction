from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

root = Path(__file__).resolve().parent
results = root / "results"
seed = 42
inputs = ["Call Failure", "Complains", "Subscription Length", "Charge Amount",
          "Seconds of Use", "Frequency of use", "Frequency of SMS",
          "Distinct Called Numbers", "Age Group", "Tariff Plan"]
counts = ["Call Failure", "Subscription Length", "Seconds of Use", "Frequency of use",
          "Frequency of SMS", "Distinct Called Numbers"]


def readData():
    data = pd.read_csv(root / "data/customerChurn.csv")
    data.columns = [" ".join(name.split()) for name in data.columns]
    return data


def splitData(data):
    groups = data.groupby(inputs, dropna=False, sort=False).ngroup()
    split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    trainRows, testRows = next(split.split(data[inputs], data.Churn, groups))
    train = data.iloc[trainRows].copy()
    test = data.iloc[testRows].copy()
    trainGroups = groups.iloc[trainRows]
    assert set(trainGroups).isdisjoint(groups.iloc[testRows])

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed + 1)
    folds = list(cv.split(train[inputs], train.Churn, trainGroups))
    for fitRows, validRows in folds:
        assert set(trainGroups.iloc[fitRows]).isdisjoint(trainGroups.iloc[validRows])
    return train, test, folds


def makePipeline(model, scale=True, usePca=False):
    steps = [("fill", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    if usePca:
        steps.append(("pca", PCA(n_components=0.95, svd_solver="full")))
    steps.append(("model", model))
    return Pipeline(steps)


def describeData(train, test, folds):
    results.mkdir(exist_ok=True)
    split = pd.Series("test", index=train.index.union(test.index), name="part")
    for number, (_, valid) in enumerate(folds, start=1):
        split.loc[train.index[valid]] = f"fold {number}"
    split.to_csv(results / "split.csv", index_label="rowId")

    table = train.drop(columns="Churn").describe().T
    table["missing"] = train.isna().sum()
    table["unique"] = train.nunique()
    table["outliers"] = np.nan
    for name in counts:
        first, third = train[name].quantile([0.25, 0.75])
        limit = 1.5 * (third - first)
        table.loc[name, "outliers"] = (~train[name].between(first-limit, third+limit)).sum()
    table.to_csv(results / "trainingData.csv", float_format="%.4f")
    print("Training rows", len(train), "Test rows", len(test))
    print("Training class counts", train.Churn.value_counts().to_dict())
    print("Repeated training profiles", train.duplicated(inputs).sum())
    print(table[["min", "50%", "max", "missing", "unique", "outliers"]])


if __name__ == "__main__":
    describeData(*splitData(readData()))
