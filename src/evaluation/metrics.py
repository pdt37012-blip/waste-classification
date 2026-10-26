"""Tính toán các chỉ số đánh giá mô hình."""

from typing import Any
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support

def compute_metrics(tar,pred,class_names) -> dict[str, Any]:
    acc = accuracy_score(tar, pred)
    precision, recall, f1, _ = precision_recall_fscore_support(tar, pred, average="macro", zero_division=0)
    cm = confusion_matrix(tar, pred)
    report = classification_report(tar, pred, target_names=class_names, digits=4, zero_division=0)
    return {
        "accuracy": float(acc),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "confusion_matrix": cm.tolist(),
        "report": report,
    }