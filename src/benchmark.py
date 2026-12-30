"""Scores every approach on the same students and saves the tables in artifacts/.

    python -m src.benchmark

Every placement model trains on the 80,000 training students of the course project. It is then scored twice:
on the project's 20,000 test students, using what happened to them, and on 300,000 fresh students from the
recovered recipe, using their true chances. The second score has almost no luck in it, so that is the one to trust.

The settings of the tuned models come from a wide search that used the training students only.
"""
import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline as make_smote_pipeline
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.special import logit
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    AdaBoostClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV, cross_val_predict, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBClassifier

from src.approach import FEATURES, inputs, placement_model, points_model, risk_cutoff, salary_model
from src.data import ROOT, fresh_students, load_students, split_for_placement, split_for_salary
from src.generator import SALARY_NOISE, generate, true_mean_salary, true_probability
from src.scoring import score

RECOMMENDED = "Logistic regression, 13 features"
CLASS_WEIGHTS = "Logistic regression with class weights"
SMOTE_FOREST = "Random forest with SMOTE"
TRUE_CHANCES = "The true chances"
DATASET_2026 = ROOT / "data" / "raw" / "student_placement_prediction_dataset_2026.csv"


def placement_approaches():
    """(name, used in the course project, model)"""
    boosting = LGBMClassifier(
        n_estimators=559, learning_rate=0.0813, max_depth=1, linear_tree=True, linear_lambda=25.36, reg_lambda=41.2,
        min_child_samples=956, subsample=0.7626, subsample_freq=1, colsample_bytree=0.6564, max_bin=16,
        random_state=0, verbose=-1,
    )
    forest = RandomForestClassifier(300, min_samples_leaf=20, n_jobs=-1, random_state=0)
    vote = VotingClassifier([
        ("logistic", LogisticRegression()),
        ("forest", RandomForestClassifier(200, min_samples_split=10, n_jobs=-1, random_state=42)),
        ("adaboost", AdaBoostClassifier(n_estimators=200, learning_rate=1.0, random_state=42)),
    ], voting="soft")
    stack = StackingClassifier(
        [("logistic", LogisticRegression()), ("boosting", boosting), ("forest", forest)],
        final_estimator=make_pipeline(FunctionTransformer(logit), LogisticRegression()),
    )
    project_forest = RandomForestClassifier(
        500, criterion="entropy", min_samples_split=5, max_features="sqrt", n_jobs=-1, random_state=42
    )
    return [
        (RECOMMENDED, False, placement_model()),
        ("Logistic regression, all 16 features", False, make_pipeline(inputs(FEATURES), LogisticRegression())),
        (CLASS_WEIGHTS, True, make_pipeline(inputs(FEATURES), LogisticRegression(class_weight="balanced"))),
        ("Logistic regression with SMOTE", False,
         make_smote_pipeline(inputs(FEATURES), SMOTE(random_state=42), LogisticRegression())),
        ("Logistic regression after PCA", False, make_pipeline(inputs(FEATURES), PCA(0.95), LogisticRegression())),
        ("Neural network, tuned", False,
         make_pipeline(inputs(FEATURES), MLPClassifier((16,), activation="tanh", solver="lbfgs", alpha=100, random_state=0))),
        ("Boosted trees (LightGBM), tuned", False, make_pipeline(inputs(FEATURES), boosting)),
        ("Boosted trees (XGBoost), default settings", True, make_pipeline(inputs(FEATURES), XGBClassifier())),
        ("Random forest, tuned", False, make_pipeline(inputs(FEATURES), forest)),
        # The project's plain forest had class weights, which newer versions of scikit-learn use in a different way.
        ("Random forest, default settings", False,
         make_pipeline(inputs(FEATURES), RandomForestClassifier(n_jobs=-1, random_state=42))),
        (SMOTE_FOREST, True, make_smote_pipeline(inputs(FEATURES), SMOTE(random_state=42), project_forest)),
        ("Same random forest without SMOTE", False, make_pipeline(inputs(FEATURES), project_forest)),
        ("Vote of logistic regression, forest and AdaBoost", False, make_pipeline(inputs(FEATURES), vote)),
        ("Stack of logistic regression, LightGBM and forest", False, make_pipeline(inputs(FEATURES), stack)),
    ]


def compare_placement(train, test, fresh):
    """Returns the table and, for the next step, every model's chances for the test and the fresh students."""
    truth = {"test": test["placement_status"], "fresh": true_probability(fresh)}
    chances = {TRUE_CHANCES: {"test": true_probability(test), "fresh": truth["fresh"]}}
    course_project = {TRUE_CHANCES: False}
    for name, used, model in placement_approaches():
        start = time.time()
        model.fit(train[FEATURES], train["placement_status"])
        chances[name] = {"test": model.predict_proba(test[FEATURES])[:, 1],
                         "fresh": model.predict_proba(fresh[FEATURES])[:, 1]}
        course_project[name] = used
        print(f"  {name}: {time.time() - start:.0f} s", flush=True)
    rows = []
    for name, chance in chances.items():
        row = {"approach": name, "course_project": course_project[name]}
        for group in ("test", "fresh"):
            row |= {f"{group}_{metric}": value for metric, value in score(truth[group], chance[group]).items()}
        rows.append(row)
    return pd.DataFrame(rows).sort_values("fresh_auc", ascending=False), chances


def compare_calls(train, test, fresh, chances):
    """What happens when each model decides which students get a counselling session."""
    truth = true_probability(fresh)
    ours = chances[RECOMMENDED]
    out_of_fold = cross_val_predict(placement_model(), train[FEATURES], train["placement_status"], cv=5,
                                    method="predict_proba")[:, 1]
    grid = np.arange(0.5, 0.75, 0.005)
    best_macro_f1 = grid[np.argmax([score(train["placement_status"], out_of_fold, c)["macro_f1"] for c in grid])]
    rules = [
        ("Riskiest 20%", RECOMMENDED, np.quantile(ours["fresh"], 0.2)),
        ("Risk of 1 in 3 or more", RECOMMENDED, 1 - risk_cutoff(2)),
        ("Best macro-F1 on the training data", RECOMMENDED, best_macro_f1),
        ("Chance of 50% or less", RECOMMENDED, 0.5),
        ("Chance of 50% or less", CLASS_WEIGHTS, 0.5),
        ("Chance of 50% or less", SMOTE_FOREST, 0.5),
        ("Chance of 60% or less", SMOTE_FOREST, 0.6),
        ("Chance of 50% or less", "Random forest, default settings", 0.5),
        ("Chance of 50% or less", "Boosted trees (XGBoost), default settings", 0.5),
    ]
    rows = []
    for rule, name, cutoff in rules:
        on_fresh = score(truth, chances[name]["fresh"], cutoff)
        on_test = score(test["placement_status"], chances[name]["test"], cutoff)
        same_calls = score(truth, ours["fresh"], np.quantile(ours["fresh"], on_fresh["called"]))
        rows.append({
            "rule": rule, "approach": name, "cutoff": cutoff,
            "calls_per_1000": 1000 * on_fresh["called"],
            "unplaced_caught": on_fresh["unplaced_caught"],
            "recommended_with_as_many_calls": same_calls["unplaced_caught"],
            "test_accuracy": on_test["accuracy"], "test_macro_f1": on_test["macro_f1"],
            "test_unplaced_caught": on_test["unplaced_caught"],
        })
    return pd.DataFrame(rows)


def compare_salary(students, fresh):
    """Placed students only. `off_by` is the distance to the true average salary, which no luck can change."""
    train, test = split_for_salary(students)
    fresh = fresh[fresh["placement_status"] == 1]
    models = [
        ("Linear regression, 7 features", False, salary_model()),
        ("Ridge, all 16 features", True, make_pipeline(inputs(FEATURES), Ridge())),
        ("Boosted trees (LightGBM), tuned", False, make_pipeline(inputs(FEATURES), LGBMRegressor(
            n_estimators=1516, learning_rate=0.0435, num_leaves=2, min_child_samples=34, reg_lambda=1.8,
            subsample=0.804, subsample_freq=1, colsample_bytree=0.5, random_state=0, verbose=-1))),
        ("Random forest, tuned", False, make_pipeline(inputs(FEATURES), RandomForestRegressor(
            200, min_samples_leaf=6, max_features=0.6, n_jobs=-1, random_state=0))),
    ]
    rmse = lambda error: float(np.sqrt(np.mean(np.square(error))))
    rows = [{"approach": "The true averages", "course_project": False,
             "test_rmse": rmse(true_mean_salary(test) - test["salary_package_lpa"]), "off_by": 0.0}]
    for name, used, model in models:
        model.fit(train[FEATURES], train["salary_package_lpa"])
        rows.append({"approach": name, "course_project": used,
                     "test_rmse": rmse(model.predict(test[FEATURES]) - test["salary_package_lpa"]),
                     "off_by": rmse(model.predict(fresh[FEATURES]) - true_mean_salary(fresh))})
    table = pd.DataFrame(rows)
    table["rmse_to_expect"] = np.hypot(table["off_by"], SALARY_NOISE)
    return table


def small_data_models():
    """The tuned ones all use the same method: 5-fold cross-validation on the past students."""
    def tuned(model, setting, values):
        return make_pipeline(inputs(FEATURES), GridSearchCV(model, {setting: values}, scoring="neg_log_loss", cv=5))

    return {
        "Points score, no training": points_model(),
        "Logistic regression, default penalty": make_pipeline(inputs(FEATURES), LogisticRegression()),
        "Logistic regression, tuned penalty": tuned(LogisticRegression(), "alpha", np.logspace(4, -2, 13)),
        "Boosted trees, tuned": tuned(
            LGBMClassifier(max_depth=2, learning_rate=0.05, min_child_samples=20, reg_lambda=10, subsample=0.7,
                           subsample_freq=1, colsample_bytree=0.5, n_jobs=1, random_state=0, verbose=-1),
            "n_estimators", [10, 25, 50, 100, 200, 400, 800]),
        "Random forest, tuned": tuned(RandomForestClassifier(200, random_state=0), "min_samples_leaf", [3, 10, 30, 100]),
    }


def score_one_college(n, repeat, judge, truth):
    """Trains every model on `n` past students and scores it on the fresh students in `judge`."""
    past = generate(seed=n + repeat, n=n)
    rows = []
    for name, model in small_data_models().items():
        model.fit(past[FEATURES], past["placement_status"])
        result = score(truth, model.predict_proba(judge[FEATURES])[:, 1])
        rows.append({"students": n, "approach": name, "auc": result["auc"], "log_loss": result["log_loss"]})
    return rows


def compare_small_data(fresh):
    """The same question for a college with fewer past students, repeated because small samples depend on luck."""
    judge = fresh.head(50_000)
    truth = true_probability(judge)
    repeats = {100: 40, 200: 40, 500: 25, 1000: 20, 2000: 10, 5000: 8, 10_000: 5}
    colleges = Parallel(n_jobs=-1)(
        delayed(score_one_college)(n, repeat, judge, truth) for n in repeats for repeat in range(repeats[n]))
    average = pd.DataFrame(sum(colleges, [])).groupby(["students", "approach"], sort=False).mean().reset_index()
    average["best_possible_log_loss"] = score(truth, truth)["log_loss"]
    average["same_chance_for_all_log_loss"] = score(truth, np.full(len(truth), truth.mean()))["log_loss"]
    return average


def compare_2026_dataset():
    """The other placement file, from 2026, split the same way as the first one."""
    students = pd.read_csv(DATASET_2026)
    placed = (students["placement_status"] == "Placed").astype(int)
    features = students.drop(columns=["student_id", "placement_status", "salary_package_lpa"])
    categories = ["gender", "branch", "college_tier", "volunteer_experience"]
    X_train, X_test, y_train, y_test = train_test_split(features, placed, test_size=0.2, random_state=42, stratify=placed)
    models = {
        "Logistic regression": LogisticRegression(),
        "Boosted trees (LightGBM), tuned": LGBMClassifier(
            n_estimators=1176, learning_rate=0.05, num_leaves=2, min_child_samples=20, reg_lambda=10, max_bin=63,
            colsample_bytree=0.4, extra_trees=True, random_state=0, verbose=-1),
        "Random forest, tuned": RandomForestClassifier(
            300, min_samples_leaf=50, max_features=0.33, max_samples=0.3, n_jobs=-1, random_state=0),
    }
    rows = []
    for name, model in models.items():
        model = make_pipeline(inputs(features.columns, categories), model).fit(X_train, y_train)
        rows.append({"approach": name} | score(y_test, model.predict_proba(X_test)[:, 1]))
    return pd.DataFrame(rows)


def main():
    (ROOT / "artifacts").mkdir(exist_ok=True)
    students, fresh = load_students(), fresh_students()
    train, test = split_for_placement(students)

    def save(table, name):
        table.to_csv(ROOT / "artifacts" / f"{name}.csv", index=False, float_format="%.6f")
        print(f"artifacts/{name}.csv\n{table.round(4).to_string(index=False)}\n", flush=True)

    placement, chances = compare_placement(train, test, fresh)
    save(placement, "placement")
    save(compare_calls(train, test, fresh, chances), "calls")
    save(compare_salary(students, fresh), "salary")
    save(compare_2026_dataset(), "dataset_2026")
    save(compare_small_data(fresh), "small_data")


if __name__ == "__main__":
    main()
