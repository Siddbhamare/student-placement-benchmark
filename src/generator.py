"""The recipe that produced the dataset, recovered from the data itself.

`generate(seed=42)` rebuilds the published Kaggle CSV byte for byte (see tests/test_generator.py).
Because the recipe is known, so is the best score any model could reach: `true_probability`
and `true_mean_salary` are the perfect predictions given the 16 features.
"""
import numpy as np
import pandas as pd
from scipy.special import expit

BRANCH = {"CSE": 0.42, "ECE": 0.30, "ME": 0.12, "CE": 0.05, "EE": 0.20, "IT": 0.38, "Chemical": 0.0}
TIER = {"Tier-1": 1.1, "Tier-2": 0.5, "Tier-3": 0.0}
PLACEMENT_WEIGHTS = {
    "cgpa": 0.30, "coding_skills": 0.15, "dsa_score": 0.12, "aptitude_score": 0.01, "communication_skills": 0.08,
    "internships": 0.8 / 3, "projects_count": 0.7 / 5, "certifications": 0.5 / 4, "hackathons": 0.3 / 3,
    "open_source_contributions": 0.2 / 2, "backlogs": -0.5 / 3,
}  # ml_knowledge, system_design and extracurriculars have no effect on placement
PLACEMENT_CONSTANT, PLACEMENT_NOISE = -5.4, 0.5

SALARY_TIER = {"Tier-1": 2.5, "Tier-2": 0.5, "Tier-3": 0.0}
SALARY_WEIGHTS = {"cgpa": 0.8, "coding_skills": 0.5, "dsa_score": 0.6, "ml_knowledge": 0.4,
                  "system_design": 0.3, "internships": 1.2}
SALARY_NOISE = 1.2


def placement_score(df):
    score = PLACEMENT_CONSTANT + df["branch"].map(BRANCH).astype(float) + df["college_tier"].map(TIER).astype(float)
    return (score + sum(w * df[c] for c, w in PLACEMENT_WEIGHTS.items())).to_numpy()


def true_probability(df):
    """P(placed | features): the logistic score averaged over the hidden noise the features cannot show."""
    nodes, weights = np.polynomial.hermite_e.hermegauss(40)
    return expit(placement_score(df)[:, None] + PLACEMENT_NOISE * nodes) @ (weights / weights.sum())


def true_mean_salary(df):
    return (df["college_tier"].map(SALARY_TIER).astype(float) + sum(w * df[c] for c, w in SALARY_WEIGHTS.items())).to_numpy()


def generate(seed=42, n=100_000):
    rs = np.random.RandomState(seed)
    normal = lambda mean, sd, lo, hi, digits: np.round(np.clip(rs.normal(mean, sd, n), lo, hi), digits)
    count = lambda p: rs.choice(len(p), n, p=p)
    d = {}
    d["branch"] = rs.choice(list(BRANCH), n, p=[0.25, 0.15, 0.12, 0.10, 0.12, 0.16, 0.10])
    d["college_tier"] = rs.choice(list(TIER), n, p=[0.15, 0.40, 0.45])
    tier_cgpa = pd.Series(d["college_tier"]).map({"Tier-1": 7.6, "Tier-2": 7.3, "Tier-3": 7.0}).to_numpy()
    d["cgpa"] = np.round(np.clip(rs.normal(tier_cgpa, 0.9), 4, 10), 2)
    d["coding_skills"] = normal(6, 1.5, 1, 10, 1)
    d["aptitude_score"] = normal(65, 12, 20, 100, 1)
    d["communication_skills"] = normal(6, 1.5, 1, 10, 1)
    d["dsa_score"] = normal(5.5, 1.8, 1, 10, 1)
    d["ml_knowledge"] = normal(4.5, 2, 0, 10, 1)
    d["system_design"] = normal(4, 1.8, 0, 10, 1)
    d["internships"] = count([0.30, 0.40, 0.20, 0.10])
    d["projects_count"] = count([0.05, 0.20, 0.30, 0.25, 0.15, 0.05])
    d["certifications"] = count([0.20, 0.35, 0.25, 0.15, 0.05])
    d["hackathons"] = count([0.50, 0.30, 0.15, 0.05])
    d["open_source_contributions"] = count([0.65, 0.25, 0.10])
    d["backlogs"] = count([0.65, 0.20, 0.10, 0.05])
    d["extracurriculars"] = count([0.30, 0.35, 0.25, 0.10])
    df = pd.DataFrame(d)
    hidden = rs.normal(0, PLACEMENT_NOISE, n)
    df["placement_status"] = (rs.random_sample(n) < expit(placement_score(df) + hidden)).astype(int)
    salary = np.round(true_mean_salary(df) + rs.normal(0, SALARY_NOISE, n), 2)
    df["salary_package_lpa"] = np.where(df["placement_status"] == 1, salary, np.nan)
    columns = ["branch", "college_tier", "cgpa", "backlogs", "coding_skills", "dsa_score", "aptitude_score",
               "communication_skills", "ml_knowledge", "system_design", "internships", "projects_count",
               "certifications", "hackathons", "open_source_contributions", "extracurriculars",
               "placement_status", "salary_package_lpa"]
    return df[columns]
