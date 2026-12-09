# SmartIssue 🛠️ – AI-Powered Software Issue Prioritization

SmartIssue reads the title and description of a software bug report and predicts its priority (**High, Medium or Low**), so development teams can triage new issues faster. It combines an NLP classification model with a Streamlit app where users submit issues and developers see them sorted by predicted priority.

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
5. **Model** – Linear SVM with balanced class weights to give the smaller classes more importance.
6. **App** – the trained model and vectorizer are saved as one bundle and loaded by the Streamlit app. Submitted issues are stored in SQLite.

## Tech stack

Python · scikit-learn · pandas · NumPy · Streamlit · SQLite · joblib

## Project structure

```text
├── SmartIssue/
│   ├── streamlit_app.py      # Streamlit app
│   ├── database/db.py        # SQLite storage for submitted issues
│   ├── models/               # Saved model + TF-IDF vectorizer bundle
│   └── requirements.txt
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
