# utils/metrics.py
from typing import Tuple
import numpy as np
import torch

def macro_f1_score(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    f1s = []
    for c in range(n_classes):
        tp = ((y_true == c) & (y_pred == c)).sum()
        fp = ((y_true != c) & (y_pred == c)).sum()
        fn = ((y_true == c) & (y_pred != c)).sum()
        prec = tp / (tp + fp + 1e-12)
        rec  = tp / (tp + fn + 1e-12)
        f1 = 0.0 if (prec+rec)==0 else (2*prec*rec)/(prec+rec+1e-12)
        f1s.append(f1)
    return float(np.mean(f1s))

def roc_auc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    # Simple ROC AUC via ranking (Mann–Whitney U)
    # assuming ties handled by average rank
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(y_score)+1)
    pos = (y_true == 1)
    n_pos = pos.sum()
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0: return 0.5
    sum_ranks_pos = ranks[pos].sum()
    auc = (sum_ranks_pos - n_pos*(n_pos+1)/2) / (n_pos*n_neg)
    return float(auc)

@torch.no_grad()
def eval_batch(outputs, targets, n_classes_action: int, n_classes_point: int):
    pa = outputs["logits_action"].argmax(dim=-1).cpu().numpy()
    pp = outputs["logits_point"].argmax(dim=-1).cpu().numpy()
    ps = torch.sigmoid(outputs["logits_server"]).cpu().numpy()

    ya = targets["y_action"].cpu().numpy()
    yp = targets["y_point"].cpu().numpy()
    ys = targets["y_server"].cpu().numpy()

    f1a = macro_f1_score(ya, pa, n_classes_action)
    f1p = macro_f1_score(yp, pp, n_classes_point)
    auc = roc_auc_binary(ys, ps)
    return f1a, f1p, auc
