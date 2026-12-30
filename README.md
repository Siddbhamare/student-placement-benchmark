# Student placement: the best approach

[![ci](https://github.com/Siddbhamare/student-placement-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/Siddbhamare/student-placement-benchmark/actions/workflows/ci.yml)

**Plain logistic regression is the best model for this data. It reaches an AUC of 0.6841, and the best possible is 0.6844.** AUC is how often a model ranks a placed student above an unplaced one, and 0.5 is guessing. "Placed" means hired through campus recruiting. This is my follow-up, made with Claude after a university course, to a group project that predicted which students get placed and what they earn.

> **The best possible score is known because the students are invented.** This synthetic Kaggle file came from a recipe: a formula that adds up weighted features, plus numpy's random numbers with seed 42. The recipe was worked out from the data and rebuilds the file byte for byte, so every student's true chance is known. The scores say nothing about real students.

![14 approaches and their distance to the best possible AUC of 0.6844. Plain logistic regression is the closest.](reports/figures/approaches.png)

The [notebook](notebooks/01_best_approach.ipynb) tells the whole story, with the code. To try the models, use the [web page](https://huggingface.co/spaces/siddbhamare/student-placement-calculator): describe a student and see the chance of placement and the salary.

## What to use

| Question | Answer |
|---|---|
| Who gets placed? | **Logistic regression on 13 features**, without class weights and without SMOTE |
| What do they earn? | **Linear regression on 7 features**, within 1.53 LPA (lakh rupees a year; 1 lakh = 100,000) for 80% of students |
| Whom to help? | **Call the riskiest students first**, until the counselling sessions run out |
| Only about 200 past students? | **A simple points score**: every feature counts the same, and backlogs (failed courses) count against |

The models and the rule are in [`src/approach.py`](src/approach.py).

## Before and after

Each model calls a student in for counselling when the chance of placement looks low. These are the scores on the course project's 20,000 test students. The chart above uses other students. On these 20,000, knowing every true chance scores an AUC of 0.6858 and an accuracy of 69.9%. Saying "placed" for everyone is right for 68.5%.

| | Model | Calls a student when the chance of placement is | AUC | Accuracy | Macro-F1 | Unplaced students reached |
|---|---|---|---|---|---|---|
| Course project | Logistic regression with class weights | 50% or less | 0.6856 | 63.3% | 0.614 | 65% |
| Course project | Random forest with SMOTE | 60% or less | 0.6718 | 65.1% | 0.615 | 55% |
| Course project | Random forest with SMOTE | 50% or less | 0.6718 | 69.0% | 0.576 | 27% |
| Course project | Random forest, default settings, without the project's class weights | 50% or less | 0.6624 | 69.3% | 0.539 | 18% |
| Course project | XGBoost, default settings | 50% or less | 0.6654 | 68.8% | 0.556 | 23% |
| **Recommended** | Plain logistic regression | 50% or less | 0.6856 | 69.9% | 0.553 | 20% |
| **Recommended** | Plain logistic regression | 63.5% or less, chosen on the training data | 0.6856 | 66.7% | 0.624 | 52% |
| **Recommended** | Plain logistic regression | 66.7% or less (a risk of 1 in 3 or more) | 0.6856 | 64.5% | 0.618 | 60% |

**The project had already picked the right model.** Its logistic regression ranks students as well as the recommended one. What is new is that the percentages are honest and the cutoff is a choice. The three recommended rows are one model with three cutoffs: the first is best for accuracy, the second for macro-F1 (the average F1 score of the two groups), and the third reaches more unplaced students. With the same number of calls, the project's logistic regression reaches just as many, and its forests and XGBoost 1 to 2 percentage points fewer.

![Calling the riskiest students first reaches far more unplaced students than calling at random. The course project's models are single points on or just below that curve.](reports/figures/calls.png)

Newer library versions moved the project's accuracy scores by up to 0.1 percentage points from the submitted ones. The plain random forest is the exception. The project gave it class weights, which newer versions of scikit-learn use in a different way, so the table shows it without them. The submitted forest had an accuracy of 69.2% and a macro-F1 of 0.52, and it reached 15% of the unplaced students.

## What we learned

- **Class weights and SMOTE don't make a model better.** With them, logistic regression ranks the students practically the same, but its percentages break: when the model with class weights says 50%, the true chance is 68%. To call more students, move the cutoff instead. The project's forest ranks students slightly better without SMOTE (AUC 0.6760 against 0.6718).
- **The cutoff matters more than the model.** Say that missing a student who needed help is as bad as wasting two sessions. Then call everyone whose risk is above 1 in 3. That does only 0.1% more harm than knowing every true chance. With the usual 50% cutoff it is 14%.
- **If several colleges share the sessions, first decide how to split them.** One list with room for a fifth of all students reaches 50% of the unplaced students from Tier-3 colleges, but only 2% of those from Tier-1. A better model wouldn't change that.
- **The simplest model wins because the recipe is simple.** It adds up weighted features, which is what logistic regression assumes. Forests, boosted trees, votes and PCA only add noise or lose information.
- **The project's salary model was already as good as it gets.** Its Ridge model, this linear regression and the true average salaries all have a test RMSE of 1.1853 LPA. The rest is luck.
- **With very few past students, simple points beat every trained model.** Count every feature equally, with backlogs against. With 200 past students, that ranks students better than the best trained model (AUC 0.645 against 0.627). From about 500, logistic regression is ahead again. Then tune its penalty (`alpha` in scikit-learn), because the default gives poor percentages on small data.
- **The other placement file gives the same answer.** On a [second Kaggle dataset](#data), from 2026, tuned boosted trees reach an AUC of 0.5845 and logistic regression 0.5849.

## Run it

You need Python 3.12 or newer. If LightGBM doesn't load on a Mac, run `brew install libomp`.

```bash
git clone https://github.com/Siddbhamare/student-placement-benchmark
cd student-placement-benchmark
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

```bash
python -m pytest                               # 11 tests, about 10 seconds
python -m src.benchmark                        # trains everything and rewrites artifacts/, about 5 minutes
jupyter lab notebooks/01_best_approach.ipynb   # "Run All Cells" redraws the charts, about 10 seconds
```

The tables were made with scikit-learn 1.10.0, LightGBM 4.7.0, XGBoost 3.5.0 and numpy 2.6.0. Other versions can move the tree models' scores a little.

## What is where

| Path | What it does |
|---|---|
| `src/approach.py` | The recommended models, the points score, and the rule for whom to call |
| `src/generator.py` | The recovered recipe. It makes new students and knows their true chances |
| `src/benchmark.py` | Trains and scores every approach |
| `src/scoring.py`, `src/data.py`, `src/figures.py` | The scores, the course project's split, the charts |
| `artifacts/` | The result tables |
| `placement_page/` | The web page, as published on Hugging Face. It holds the weights of the two trained models |
| `tests/` | The recipe rebuilds the file, the scores agree with scikit-learn, and the models come as close to the truth as claimed |

## Limitations

- **Both datasets are synthetic and suit a straight-line model.** Real placements may have hard rules, such as a minimum CGPA. On real data, compare logistic regression with boosted trees before trusting it.
- **The recipe is only the judge.** No model gets to see it, and no setting was chosen with it. The tuned models' settings come from a search over about 2,600 settings that used the training students. That search isn't included here.
- **High risk is not the same as benefiting most.** The data doesn't record any counselling, so it can't show whether a session helps.

## Data

Both datasets come from Kaggle, which lists them as CC0 (public domain). The files are in `data/raw/`:

- `student_placement_synthetic.csv`: [Student Placement Prediction Dataset](https://www.kaggle.com/datasets/suhanigupta04/student-placement-prediction-dataset) by suhanigupta04. Almost everything here is about this one.
- `student_placement_prediction_dataset_2026.csv`: [Student Placement Prediction Dataset 2026](https://www.kaggle.com/datasets/sehaj1104/student-placement-prediction-dataset-2026) by sehaj1104. It is only used to check the answer on other data.

## Built with Claude Code

This follow-up was made with [Claude Code](https://claude.com/claude-code). It worked out the recipe behind the data and wrote the code, the tests, the notebook and this page. The numbers come from commands run on this repository.

## Licence

The code is under the [MIT licence](LICENSE). The data is CC0, as listed on Kaggle.
