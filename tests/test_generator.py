"""The claim everything else rests on: the recovered recipe is the one that made the data."""
from pathlib import Path

import numpy as np
from scipy.special import expit

from src.generator import PLACEMENT_NOISE, generate, placement_score, true_mean_salary, true_probability

PUBLISHED = Path(__file__).resolve().parents[1] / "data" / "raw" / "student_placement_synthetic.csv"


def test_rebuilds_the_published_file_byte_for_byte():
    assert generate().to_csv(index=False, lineterminator="\n").encode() == PUBLISHED.read_bytes()


def test_true_probability_matches_simulated_students():
    students = generate(seed=1, n=20)
    hidden = np.random.default_rng(0).normal(0, PLACEMENT_NOISE, (20, 400_000))
    simulated = expit(placement_score(students)[:, None] + hidden).mean(axis=1)
    assert np.abs(simulated - true_probability(students)).max() < 0.001


def test_salaries_scatter_around_the_true_mean_by_1_2_lpa():
    students = generate(seed=2)
    error = (students["salary_package_lpa"] - true_mean_salary(students)).dropna()
    assert abs(error.mean()) < 0.02 and abs(error.std() - 1.2) < 0.02
