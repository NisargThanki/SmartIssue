# SmartIssue 🛠️ – AI-Powered Software Issue Prioritization

SmartIssue reads the title and description of a software bug report and predicts its priority (**High, Medium or Low**), so development teams can triage new issues faster. It combines an NLP classification model with a Streamlit app where users submit issues and developers see them sorted by predicted priority.

Any team can also train SmartIssue on its **own labelled issues** (for example a web, cloud or mobile product) and get the same developer dashboard with its own priority levels.

![Developer dashboard](screenshots/dashboard-dark.png)

Built for **INFO-6148 Natural Language Processing 1** at Fanshawe College.

## Results

| Model (TF-IDF features) | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|
| **Linear SVM (selected)** | **0.705** | **0.560** | **0.700** |
| Random Forest | 0.685 | 0.517 | 0.669 |
| Complement Naive Bayes | 0.690 | 0.504 | 0.674 |

Logistic Regression, XGBoost, LightGBM, CatBoost and an MLP classifier were also tested. Linear SVM gave the best balance across classes.

**Limitation:** the Low class is small and remains hard to predict (precision and recall around 0.25). The model learns patterns from historical labels, so its output is a suggestion for triage, not a final decision.

## How it works

1. **Data** – the ISEC SDC 2025 software-issue dataset (52,994 labelled issues). 42 issues with conflicting labels were removed, leaving 52,748.
2. **Labels** – the five original priorities (0–4) were grouped into three categories: 0–1 → High, 2 → Medium, 3–4 → Low.
3. **No data leakage** – only the issue text (title + description) is used as input. Status and Resolution were excluded because they describe what happened *after* the issue was reported.
4. **Features** – TF-IDF with up to 30,000 features, single words and two-word phrases, English stop words removed.
5. **Model** – Linear SVM (C = 0.1) with balanced class weights to give the smaller classes more importance.
6. **App** – the trained model and vectorizer are saved as one bundle and loaded by the Streamlit app. Submitted issues are stored in SQLite.

## The app

| Page | Who uses it | What it does |
|---|---|---|
| **Developer dashboard** (home) | Developers | Open issues grouped and ranked by predicted priority. Click an issue to see the full problem, change its status, route it to a team and track its response target (SLA). Queue, Kanban board and Insights views. |
| **Report an issue** | Users / support | Submit a title and description. The model predicts the priority, shows the words that drove it and saves the issue. |
| **Workspace setup** | Team lead / admin | Upload a CSV of past labelled issues, pick the text and priority columns, order the priority levels and train a new model. Set teams and response targets. Re-score existing issues. |
| **Model card** | Everyone | How the active model was trained, its results and its limitations. |

Light and dark mode are available from the sidebar. The page address keeps the open issue and filters, so a link to an issue can be shared with a teammate.

## Use it for your own product

1. Export past issues from your tracker (Jira, GitHub, Azure DevOps, Bugzilla…) as CSV.
2. Make sure it has one or more text columns (title, description) and a priority column your team already filled in, for example `P1/P2/P3` or `Critical/Major/Minor`.
3. Open **Workspace setup → Train on your data**, upload the CSV and train. The same TF-IDF + Linear SVM pipeline is trained on your data and becomes the active model.
4. Click **Re-score all issues**, then work from the **Developer dashboard**.

`SmartIssue/sample_data/webshop_issues_sample.csv` is a small synthetic file (made-up issues with P1/P2/P3 labels) for trying this flow. Real results depend on how much labelled history a team has and how consistent its labels are.

## Tech stack

Python · scikit-learn · pandas · NumPy · Streamlit · SQLite · joblib

## Project structure

```text
├── SmartIssue/
│   ├── streamlit_app.py      # Streamlit app (dashboard, report page, setup, model card)
│   ├── trainer.py            # Trains TF-IDF + Linear SVM on a team's own labelled CSV
│   ├── workspace.py          # Workspace settings: active model, priority levels, teams, SLAs
│   ├── sample_data/          # Synthetic CSV for trying custom training
│   ├── database/db.py        # SQLite storage for submitted issues
│   ├── models/               # Saved model + TF-IDF vectorizer bundle
│   └── requirements.txt
├── screenshots/              # App screenshots (light and dark mode)
├── SmartIssue_Final.ipynb    # Data cleaning, training and evaluation
└── Submission/               # Final notebook, PDF export and presentation
```

## Run the app

```bash
git clone https://github.com/NisargThanki/SmartIssue.git
cd SmartIssue/SmartIssue
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Dataset

ISEC SDC 2025 software-issue dataset (Kaggle). The dataset files are not included in this repository because of their size.
