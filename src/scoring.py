"""One way to score every placement model.

`truth` is either what happened (1 placed, 0 not placed) or, for students from the recovered recipe, their true
chance of being placed. A student with a 70% chance then counts as 0.7 placed and 0.3 unplaced, which gives the
score a model would get on average over endless repeats of the coin flips.
"""
import numpy as np
from sklearn.metrics import roc_auc_score


def score(truth, chance, cutoff=0.5):
    """`chance`: the model's chance of being placed. Students at or below `cutoff` are called "not placed"."""
    placed, chance = np.asarray(truth, float), np.asarray(chance, float)
    unplaced, called = 1 - placed, chance <= cutoff
    safe = np.clip(chance, 1e-6, 1 - 1e-6)  # a forest can say exactly 0 or 1, which has no logarithm
    n = len(chance)
    caught, missed = unplaced[called].sum(), unplaced[~called].sum()
    right, wasted = placed[~called].sum(), placed[called].sum()
    return {
        "auc": roc_auc_score(np.repeat([1, 0], n), np.tile(chance, 2), sample_weight=np.concatenate([placed, unplaced])),
        "log_loss": -np.mean(placed * np.log(safe) + unplaced * np.log(1 - safe)),
        "accuracy": (caught + right) / n,
        "macro_f1": right / (2 * right + missed + wasted) + caught / (2 * caught + missed + wasted),
        "unplaced_caught": caught / unplaced.sum(),
        "called": called.mean(),
    }
