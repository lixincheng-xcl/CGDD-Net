"""FOV-masked image-level metrics with explicit overlap and PR conventions."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
from sklearn.metrics import (auc, average_precision_score, precision_recall_curve,
                             roc_auc_score)

METRIC_NAMES = ("SE", "SP", "ACC", "F1", "AUC", "Precision", "FPR",
                "IoU_foreground", "IoU_background", "mIoU_binary", "AP",
                "AUPRC_trapz", "HD95_pixels")
METRIC_DEFINITIONS = {
    "IoU_foreground": "TP / (TP + FP + FN)",
    "IoU_background": "TN / (TN + FP + FN)",
    "mIoU_binary": "mean of foreground and background IoU; both must be defined",
    "AP": "sklearn average_precision_score; no interpolation",
    "AUPRC_trapz": "trapezoidal area under sklearn precision_recall_curve",
    "HD95_pixels": "max of directional 95th percentiles; 4-neighbour mask boundaries; pixel units",
    "undefined": "null for zero denominator or empty boundary; AUC requires both classes; AP/PR requires positives",
    "mask": "all metrics use the supplied FOV; HD95 treats pixels outside it as background",
}


def _mask(array, name):
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    if not (np.isin(array, [0, 1]).all() or np.isin(array, [0, 255]).all()):
        raise ValueError(f"{name} must be binary (0/1 or 0/255)")
    return array > 0


def _hd95(prediction, target):
    if prediction.ndim != 2:
        raise ValueError("HD95 requires two-dimensional masks")
    if not prediction.any() or not target.any():
        return None
    a = prediction & ~binary_erosion(prediction, border_value=0)
    b = target & ~binary_erosion(target, border_value=0)
    ab = distance_transform_edt(~b)[a]
    ba = distance_transform_edt(~a)[b]
    return float(max(np.percentile(ab, 95), np.percentile(ba, 95)))


def binary_metrics(probability, target, fov, threshold=0.5, *, boundary_metrics=False):
    """Score one reconstructed image; optional HD95 needs nonempty 2-D masks.

    Historical manuscript mIoU and PR-area values are retained separately in
    results/. Their aggregation is not inferred from these explicit definitions.
    """
    probability, target, fov = map(np.asarray, (probability, target, fov))
    if probability.shape != target.shape or target.shape != fov.shape:
        raise ValueError("Probability, label and FOV shapes must match")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between zero and one")
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError("Probabilities must be finite and in [0, 1]")
    truth, inside = _mask(target, "Target"), _mask(fov, "FOV")
    if not inside.any():
        raise ValueError("Empty field of view")
    scores = probability[inside]
    y, pred = truth[inside], scores >= threshold
    tp, tn = int((y & pred).sum()), int((~y & ~pred).sum())
    fp, fn = int((~y & pred).sum()), int((y & ~pred).sum())
    def divide(a, b):
        return a / b if b else None
    foreground, background = divide(tp, tp + fp + fn), divide(tn, tn + fp + fn)
    ap, pr_area = None, None
    if y.any():
        precision, recall, _ = precision_recall_curve(y, scores)
        ap = float(average_precision_score(y, scores))
        pr_area = float(auc(recall, precision))
    return dict(
        SE=divide(tp, tp + fn), SP=divide(tn, tn + fp), ACC=(tp + tn) / y.size,
        F1=divide(2 * tp, 2 * tp + fp + fn),
        AUC=float(roc_auc_score(y, scores)) if np.unique(y).size == 2 else None,
        Precision=divide(tp, tp + fp), FPR=divide(fp, fp + tn),
        IoU_foreground=foreground, IoU_background=background,
        mIoU_binary=(foreground + background) / 2
        if foreground is not None and background is not None else None,
        AP=ap, AUPRC_trapz=pr_area,
        HD95_pixels=_hd95((probability >= threshold) & inside, truth & inside)
        if boundary_metrics else None,
        TP=tp, TN=tn, FP=fp, FN=fn, pixels=int(y.size),
    )


def summarize(rows):
    """Equal image weights, with a separate valid-image count for each metric."""
    if not rows:
        raise ValueError("Cannot summarize an empty evaluation")
    output = {"images": len(rows), "aggregation": "unweighted mean of image-level metrics",
              "metric_definitions": METRIC_DEFINITIONS, "metrics": {}}
    for metric in METRIC_NAMES:
        values = [r[metric] for r in rows if r.get(metric) is not None]
        output["metrics"][metric] = {
            "mean": float(np.mean(values)) if values else None,
            "std_between_images": float(np.std(values, ddof=1)) if len(values) > 1 else None,
            "defined_images": len(values), "undefined_images": len(rows) - len(values),
        }
    output["confusion_totals"] = {k: sum(r[k] for r in rows) for k in ("TP", "TN", "FP", "FN")}
    return output
