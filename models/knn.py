import numpy as np


def getNeighbors(xTrain, row, k):
    xTrain = np.asarray(xTrain, dtype=float)
    if k < 1 or k > len(xTrain):
        raise ValueError("K must be between 1 and the number of training rows.")
    distances = np.sqrt(np.sum((xTrain - row) ** 2, axis=1))
    indexes = np.argsort(distances, kind="stable")[:k]
    return indexes, distances[indexes]


def getWeights(distances):
    if np.any(distances == 0):
        return (distances == 0).astype(float)
    return 1 / distances ** 2


def predictOne(xTrain, yTrain, row, k, weighted=False):
    indexes, distances = getNeighbors(xTrain, row, k)
    labels = np.asarray(yTrain, dtype=int)[indexes]
    weights = getWeights(distances) if weighted else None
    votes = np.bincount(labels, weights=weights, minlength=2)
    return int(np.argmax(votes))


def predictKnn(xTrain, yTrain, xTest, k, weighted=False):
    return np.array([predictOne(xTrain, yTrain, row, k, weighted) for row in xTest])
