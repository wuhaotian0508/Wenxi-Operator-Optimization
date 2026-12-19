"""Binary detection metrics used by calibration and evaluation."""

import torch


def _operating_points(scores, labels):
    order = torch.argsort(scores, descending=True, stable=True)
    scores, truth = scores[order], labels[order].long()
    ends = torch.nonzero(torch.cat([scores[1:].ne(scores[:-1]),
        torch.ones(1, dtype=torch.bool)]), as_tuple=False).flatten()
    tp = truth.cumsum(0)[ends].float()
    fp = (1 - truth).cumsum(0)[ends].float()
    reject_all = torch.nextafter(scores[0], scores.new_tensor(float("inf")))
    return (torch.cat([tp.new_zeros(1), tp / int(labels.sum())]),
            torch.cat([fp.new_zeros(1), fp / int((~labels).sum())]),
            torch.cat([reject_all.reshape(1), scores[ends]]))


def recall_at_far(scores, labels, maximum=.10):
    recall, far, thresholds = _operating_points(scores, labels)
    indices = torch.nonzero(far <= maximum + 1e-12).flatten()
    best = int(indices[0])
    for index in indices[1:].tolist():
        if recall[index] > recall[best] or (recall[index] == recall[best] and far[index] < far[best]):
            best = index
    return float(recall[best]), float(far[best]), float(thresholds[best])


def auroc_auprc(scores, labels):
    recall, far, _ = _operating_points(scores, labels)
    positives, negatives = int(labels.sum()), int((~labels).sum())
    precision = recall * positives / (recall * positives + far * negatives).clamp_min(1)
    return float(torch.trapz(recall, far)), float(((recall[1:] - recall[:-1]) * precision[1:]).sum())


def detection_metrics(probabilities, labels, threshold):
    probabilities, labels = probabilities.float().cpu(), labels.bool().cpu()
    prediction = probabilities >= float(threshold)
    tp, fp = int((prediction & labels).sum()), int((prediction & ~labels).sum())
    tn, fn = int((~prediction & ~labels).sum()), int((~prediction & labels).sum())
    recall, far = tp / max(1, tp + fn), fp / max(1, fp + tn)
    precision = tp / max(1, tp + fp)
    negative_accuracy = tn / max(1, tn + fp)
    auroc, auprc = auroc_auprc(probabilities, labels)
    recall10, far10, threshold10 = recall_at_far(probabilities, labels)
    return {"threshold": float(threshold), "balanced_accuracy": .5 * (recall + negative_accuracy),
        "positive_accuracy": recall, "negative_accuracy": negative_accuracy,
        "precision": precision, "recall": recall, "far": far,
        "f1": 2 * precision * recall / max(1e-12, precision + recall),
        "auroc": auroc, "auprc": auprc, "recall_at_far10": recall10,
        "far10": far10, "threshold_far10": threshold10,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn}
