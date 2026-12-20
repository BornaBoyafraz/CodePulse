# CodePulse — Code Risk from Git History

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688.svg)](https://fastapi.tiangolo.com/)
[![XGBoost](https://img.shields.io/badge/ML-XGBoost-orange.svg)](https://xgboost.readthedocs.io/)

CodePulse mines the commit history of a public GitHub repository and gives each recently changed file a risk score. It computes 22 signals per file (churn, coupling, authorship, cyclomatic complexity), trains an XGBoost classifier to recognise files that were touched by bug-fix commits, and uses SHAP values to show which signals moved each score.

**It is a learning project, and it does not yet prove that it can predict future bugs.** The way it is trained and tested lets the model see the future. See [Known Problems With the Method](#known-problems-with-the-method).

## Why This Is Different From Static Analysis

Static analysis reads the code. CodePulse mostly reads the commit history (19 of its 22 signals; the other three are the complexity of the current Python code). A file that has been modified 40 times in the last 30 days by 6 different authors, always alongside another file that changes a lot, has a story that a linter does not see.

## Highlights

- **SHAP explanations** — every risk score comes with the three signals that moved it most, up or down
- **File coupling** — counts how often files change together in the same commit
- **Works from a URL** — paste the address of a public GitHub repository with enough history
- **24-hour result cache** — repeat analyses are loaded from disk; only the newest 15 000 commits of a large repo are read

## Tech Stack

| Purpose | Library |
|---|---|
| Git mining | pydriller |
| Data processing | pandas, numpy |
| Cyclomatic complexity | radon |
| Machine learning | scikit-learn, xgboost |
| Explainability | shap |
| Visualization | plotly |
| Backend API | fastapi, uvicorn |
| Frontend | HTML, CSS, JavaScript, Plotly.js |
| Caching | joblib |

## How to Run Locally

```bash
git clone https://github.com/BornaBoyafraz/CodePulse.git
cd CodePulse
pip install -r requirements.txt
uvicorn api.main:app --reload
```

Open `http://localhost:8000` in your browser, enter any public GitHub repository URL, and click Analyze. The first run reads the commit history, which can take several minutes for a large repository. Runs on the same repository within 24 hours are served from the cache.

## How It Works

1. **Mine** — PyDriller walks the commit history (newest 15 000 commits, merges skipped), extracting every file touched, its author, lines changed, and commit message.
2. **Label** — Commits whose messages match bug-fix keywords (fix, bug, error, defect, patch, crash, etc.) count as bug fixes. This is a guess from the message: it says that a file was changed in a fix, not that the bug started there.
3. **Feature engineering** — For each file, 22 features are computed across four dimensions:
   - **Churn** — rolling lines changed and commit counts over 30, 60, and 90-day windows; spike detection
   - **Coupling** — counts of how often two files appear in the same commit
   - **Authorship** — bus factor score, Shannon entropy of contributor distribution
   - **Complexity** — radon cyclomatic complexity of the current code (Python files only)
4. **Split and answer key** — The cutoff is 6 months before the newest commit. Files changed before the cutoff are used for training, files changed after it for testing, and a file changed on both sides is in both. The answer for a file is "yes" if a bug-fix commit touched it in the 30 days after the cutoff.
5. **Train** — XGBoost binary classifier with `scale_pos_weight` to handle class imbalance. Training stops early when the AUC on the test files stops improving.
6. **Explain** — SHAP TreeExplainer lists the three features that moved each file's score most, in either direction.

## Known Problems With the Method

An earlier version of this README said "no data leakage, the model never sees the future". That was wrong. There are three problems:

1. **The signals are newer than the answers.** Churn, coupling, authorship and complexity are all computed up to the newest commit, but the answers come from a 30-day window that ended about five months earlier. So the model uses changes that happened after the thing it is meant to predict.
2. **The same files are in train and test.** A file that changed before and after the cutoff is in both sets, with the same signals and the same answer, so part of the test is something the model has already seen.
3. **The test set decides when training stops.** It therefore does not measure the model independently.

What this means:

- The AUC-ROC and average precision in the dashboard are too optimistic. They do not show how well CodePulse would predict future bugs.
- A risk score describes how much a file looks like the files that were in bug-fix commits in that past window. It is not a tested chance of a bug in the next 30 days.

A correct version would compute every signal only from commits before the cutoff, test on a later period, and use a separate validation set for early stopping.

## Project Structure

```
CodePulse/
├── src/
│   ├── mining/       # PyDriller commit extraction + bug-fix labeling
│   ├── features/     # Churn, coupling, authorship, complexity (22 features)
│   ├── models/       # XGBoost trainer, AUC evaluator, SHAP explainer
│   └── viz/          # Plotly chart builders (risk bar, treemap, PR curve)
├── api/              # FastAPI backend — /analyze, /results, /metrics, /file
├── frontend/         # Vanilla JS SPA — input screen + dashboard
└── data/cache/       # Mined commits (kept until deleted) and results (24 hours)
```

## Repos Tested On

- `pallets/flask`
- `psf/requests`
- `scikit-learn/scikit-learn`
- `django/django`

## Disclaimer

Risk scores are estimates based on past commit patterns, and the method has the problems described above. Use this tool to explore a repository, not to decide where bugs will appear.

## License

[MIT](LICENSE) — © 2026 Sir

---

*Solo hackathon project. Built with Python, FastAPI, XGBoost, and SHAP.*
