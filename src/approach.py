"""The recommended approach: two straight-line models, a points score for tiny colleges, and one rule for whom to call."""
import numpy as np
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

CATEGORIES = ["branch", "college_tier"]
FEATURES = CATEGORIES + [
    "cgpa", "backlogs", "coding_skills", "dsa_score", "aptitude_score", "communication_skills", "ml_knowledge",
    "system_design", "internships", "projects_count", "certifications", "hackathons", "open_source_contributions",
    "extracurriculars",
]
# The features with a clear effect in the training data. Section 3 of the notebook runs the tests that pick them.
PLACEMENT_FEATURES = [f for f in FEATURES if f not in ("ml_knowledge", "system_design", "extracurriculars")]
SALARY_FEATURES = ["college_tier", "cgpa", "coding_skills", "dsa_score", "ml_knowledge", "system_design", "internships"]


def inputs(features, categories=CATEGORIES):
    """Put the numbers on one scale and turn the categories into 0/1 columns."""
    categories = [f for f in features if f in categories]
    numbers = [f for f in features if f not in categories]
    return make_column_transformer((StandardScaler(), numbers), (OneHotEncoder(), categories))


def placement_model():
    """Chance of being placed. No class weights and no SMOTE: both would spoil the percentages."""
    return make_pipeline(inputs(PLACEMENT_FEATURES), LogisticRegression())


def salary_model():
    """Salary in LPA. Train it on placed students only; the others have no salary."""
    return make_pipeline(inputs(SALARY_FEATURES), LinearRegression())


def more_is_better(students):
    """All features as numbers where more is better. Branch stays out, because it has no natural order."""
    table = students[[f for f in FEATURES if f != "branch"]].copy()
    table["college_tier"] = table["college_tier"].map({"Tier-1": 2, "Tier-2": 1, "Tier-3": 0})
    table["backlogs"] = -table["backlogs"]
    return table.astype(float)


def add_up(columns):
    return columns.sum(axis=1, keepdims=True)


def points_model():
    """For about 200 past students or fewer. Every feature counts the same; only the step from points to chance is learned."""
    return make_pipeline(FunctionTransformer(more_is_better), StandardScaler(), FunctionTransformer(add_up), LogisticRegression())


def riskiest(risk, sessions):
    """Positions of the students to call when there is room for `sessions` of them, riskiest first."""
    return np.argsort(-np.asarray(risk))[:sessions]


def risk_cutoff(miss_cost):
    """Call every student whose risk is above this. `miss_cost`: how many wasted sessions are as bad as one missed student."""
    return 1 / (1 + miss_cost)
