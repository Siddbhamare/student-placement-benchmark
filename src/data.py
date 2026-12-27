"""The published file, split exactly as in the course project, and fresh students from the recovered recipe.

The two splits cross: most salary test students are placement training students. To score both models together,
use fresh students.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.generator import generate

ROOT = Path(__file__).resolve().parents[1]


def load_students():
    return pd.read_csv(ROOT / "data" / "raw" / "student_placement_synthetic.csv")


def split_for_placement(students):
    """80,000 students to train on, 20,000 to test on."""
    return train_test_split(students, test_size=0.2, random_state=42, stratify=students["placement_status"])


def split_for_salary(students):
    """Placed students only: 54,780 to train on, 13,695 to test on."""
    return train_test_split(students[students["placement_status"] == 1], test_size=0.2, random_state=42)


def fresh_students(n=300_000):
    """New students the models have never seen. For them we also know the true chance of being placed."""
    return generate(seed=20261227, n=n)
