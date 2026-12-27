"""The recommended models get as close to the truth as claimed, and the calling rule costs least."""
import numpy as np

from src.approach import FEATURES, placement_model, points_model, risk_cutoff, riskiest, salary_model
from src.data import fresh_students, load_students, split_for_placement, split_for_salary
from src.generator import generate, true_mean_salary, true_probability
from src.scoring import score

STUDENTS, FRESH = load_students(), fresh_students(100_000)
TRUE_CHANCE = true_probability(FRESH)


def test_placement_model_nearly_reaches_the_best_possible_score():
    train, _ = split_for_placement(STUDENTS)
    chance = placement_model().fit(train, train["placement_status"]).predict_proba(FRESH)[:, 1]
    best, ours = score(TRUE_CHANCE, TRUE_CHANCE), score(TRUE_CHANCE, chance)
    assert 0 < best["auc"] - ours["auc"] < 0.0004
    assert 0 < ours["log_loss"] - best["log_loss"] < 0.0005  # class weights or SMOTE would fail here


def test_salary_model_finds_the_true_average_salary():
    train, _ = split_for_salary(STUDENTS)
    predicted = salary_model().fit(train, train["salary_package_lpa"]).predict(FRESH)
    assert np.abs(predicted - true_mean_salary(FRESH)).max() < 0.1


def test_points_rank_better_than_logistic_regression_with_100_students():
    def average_auc(model):
        colleges = [generate(seed=seed, n=100) for seed in range(20)]
        return np.mean([score(TRUE_CHANCE, model.fit(past[FEATURES], past["placement_status"]).predict_proba(FRESH)[:, 1])["auc"]
                        for past in colleges])
    assert average_auc(points_model()) > average_auc(placement_model()) + 0.02


def test_riskiest_students_come_first():
    assert list(riskiest([0.2, 0.9, 0.5, 0.7], sessions=2)) == [1, 3]


def test_no_other_cutoff_costs_less():
    miss_cost, risk = 3, 1 - TRUE_CHANCE
    cost = {cutoff: np.where(risk > cutoff, TRUE_CHANCE, miss_cost * risk).mean() for cutoff in np.arange(0.05, 0.65, 0.01)}
    assert abs(min(cost, key=cost.get) - risk_cutoff(miss_cost)) < 0.011
