import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)

missCost = 5


def getScores(model, data):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(data)[:, 1]
    return model.decision_function(data)


def getMetrics(actual, scores, threshold):
    predicted = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(actual, predicted),
            "precision": precision_score(actual, predicted, zero_division=0),
            "recall": recall_score(actual, predicted, zero_division=0),
            "f1": f1_score(actual, predicted, zero_division=0),
            "auc": roc_auc_score(actual, scores),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "cost": int(fp + missCost * fn)}


def chooseThreshold(actual, scores, cost):
    fpr, tpr, thresholds = roc_curve(actual, scores, drop_intermediate=False)
    fp = np.rint(fpr * (actual == 0).sum()).astype(int)
    fn = np.rint((1 - tpr) * (actual == 1).sum()).astype(int)
    total = fp + cost * fn
    best = min(range(len(total)), key=lambda i: (total[i], fn[i]))
    threshold = thresholds[best] if best else np.nextafter(scores.max(), np.inf)
    return float(threshold), int(total[best])
