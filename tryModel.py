"""Try a change on validation data without replacing the submitted model."""
from argparse import ArgumentParser
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
from preprocessing import readData, splitData, inputs, makePipeline, seed
from metrics import getMetrics


def tryModel(args):
    train, _, folds = splitData(readData())
    columns = [name for name in inputs if name != args.remove]
    if args.model == "knn":
        model = KNeighborsClassifier(n_neighbors=args.k)
    elif args.model == "tree":
        model = DecisionTreeClassifier(max_depth=args.depth, random_state=seed)
    else:
        model = RandomForestClassifier(n_estimators=150, random_state=seed)
    pipeline = makePipeline(model, scale=args.model == "knn" and not args.raw)
    scores = cross_val_predict(pipeline, train[columns], train.Churn, cv=folds,
                               method="predict_proba")[:, 1]
    print("Validation only", args.model, len(columns), "inputs")
    for cutoff in args.cutoff:
        print("Cutoff", cutoff)
        for key, value in getMetrics(train.Churn, scores, cutoff).items():
            print(key, round(value, 4))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("model", choices=["knn", "tree", "forest"])
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--raw", action="store_true")
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--remove", choices=inputs)
    parser.add_argument("--cutoff", type=float, nargs="+", default=[0.5])
    with threadpool_limits(limits=1):
        tryModel(parser.parse_args())
