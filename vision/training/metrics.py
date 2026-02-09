import torch
from sklearn.metrics import f1_score

def multilabel_f1(y_true, y_pred, threshold=0.5):
    y_pred = (torch.sigmoid(y_pred) > threshold).int().cpu().numpy()
    y_true = y_true.cpu().numpy()
    return f1_score(y_true, y_pred, average="macro")