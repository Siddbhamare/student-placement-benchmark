"""The scores agree with scikit-learn, and scoring against true chances equals the average over many coin flips."""
import numpy as np
import pytest
from sklearn.metrics import accuracy_score, f1_score, log_loss, recall_score, roc_auc_score

from src.scoring import score

rng = np.random.default_rng(0)
TRUE_CHANCE = rng.uniform(0.2, 0.95, 4000)
MODEL = np.clip(TRUE_CHANCE + rng.normal(0, 0.1, 4000), 0.01, 0.99).round(2)  # some sit exactly on the cutoff


def scikit_learn_scores(outcome, chance, cutoff):
    says_placed = chance > cutoff
    return {
        "auc": roc_auc_score(outcome, chance),
        "log_loss": log_loss(outcome, chance),
        "accuracy": accuracy_score(outcome, says_placed),
        "macro_f1": f1_score(outcome, says_placed, average="macro"),
        "unplaced_caught": recall_score(outcome, says_placed, pos_label=0),
        "called": 1 - says_placed.mean(),
    }


def test_agrees_with_scikit_learn_on_real_outcomes():
    outcome = (rng.random(4000) < TRUE_CHANCE).astype(int)
    assert score(outcome, MODEL) == pytest.approx(scikit_learn_scores(outcome, MODEL, 0.5))


def test_true_chances_give_the_average_over_many_coin_flips():
    flips = [scikit_learn_scores((rng.random(4000) < TRUE_CHANCE).astype(int), MODEL, 0.6) for _ in range(400)]
    average = {name: np.mean([f[name] for f in flips]) for name in flips[0]}
    assert score(TRUE_CHANCE, MODEL, 0.6) == pytest.approx(average, abs=0.002)
