"""Calculate the results from the prediction of every image."""

import numpy as np


def angle_errors(yaws, predicted, class_count):
    """Return the angle in degrees between the exact yaw and the middle of the predicted class."""
    difference = np.abs(np.asarray(yaws) - np.asarray(predicted) * 360 / class_count) % 360
    return np.minimum(difference, 360 - difference)


def calculate_metrics(yaws, classes, predicted, class_names):
    """Return the metrics of a set; the averages contain only the classes that have images."""
    count = len(class_names)
    confusion = np.zeros((count, count), dtype=int)
    np.add.at(confusion, (np.asarray(classes), np.asarray(predicted)), 1)

    correct, images, answers = np.diag(confusion), confusion.sum(axis=1), confusion.sum(axis=0)
    recall = correct / np.maximum(images, 1)
    precision = correct / np.maximum(answers, 1)
    f1 = 2 * correct / np.maximum(images + answers, 1)
    present = images > 0
    return {
        "images": int(images.sum()),
        "balanced_accuracy": float(recall[present].mean()),
        "accuracy": float(correct.sum() / images.sum()),
        "macro_precision": float(precision[present].mean()),
        "macro_f1": float(f1[present].mean()),
        "median_angle_error_deg": float(np.median(angle_errors(yaws, predicted, count))),
        "classes": {
            name: {"images": int(images[i]), "accuracy": float(recall[i]) if present[i] else None,
                   "precision": float(precision[i]), "f1": float(f1[i])}
            for i, name in enumerate(class_names)
        },
        "confusion_matrix": confusion.tolist(),  # rows: true class, columns: predicted class
    }
