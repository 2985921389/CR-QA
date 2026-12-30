import numpy as np
from scipy.stats import spearmanr, pearsonr, kendalltau
def compute_srcc(pred, target):
    return spearmanr(np.asarray(pred), np.asarray(target)).correlation
def compute_plcc(pred, target):
    return pearsonr(np.asarray(pred), np.asarray(target))[0]
def compute_krcc(pred, target):
    return kendalltau(np.asarray(pred), np.asarray(target)).correlation
def compute_rmse(pred, target):
    pred = np.asarray(pred)
    target = np.asarray(target)
    return float(np.sqrt(np.mean((pred - target) ** 2)))
def compute_metrics(pred, target):
    return {
        "SRCC": compute_srcc(pred, target),
        "PLCC": compute_plcc(pred, target),
        "KRCC": compute_krcc(pred, target),
        "RMSE": compute_rmse(pred, target),
    }
