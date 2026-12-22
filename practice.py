from argparse import ArgumentParser
import numpy as np

from models.knn import getNeighbors, getWeights, predictOne


def trace(k):
    xTrain = np.array([0.5, 3, 4.5, 4.6, 4.9, 5.2, 5.3, 5.5, 7, 9.5]).reshape(-1, 1)
    yTrain = np.array([0, 0, 1, 1, 1, 0, 0, 1, 0, 0])
    row = np.array([5.0])
    indexes, distances = getNeighbors(xTrain, row, k)
    print(f"x = 5   K = {k}")
    print("value   label   distance   weight")
    for i, distance, weight in zip(indexes, distances, getWeights(distances)):
        print(f"{xTrain[i,0]:5.1f}   {yTrain[i]:5}   {distance:8.2f}   {weight:6.2f}")
    print("Majority vote", predictOne(xTrain, yTrain, row, k))
    print("Weighted vote", predictOne(xTrain, yTrain, row, k, True))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--k", type=int, choices=range(1, 11), default=3)
    trace(parser.parse_args().k)
