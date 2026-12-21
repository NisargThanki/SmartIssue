"""Train a priority model on a company's own labelled issues.

Uses the same pipeline as the original SmartIssue model: TF-IDF features
(words and two-word phrases) and a Linear SVM (C = 0.1) with balanced
class weights.
"""

from datetime import datetime

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

MIN_ROWS = 30
MIN_ROWS_PER_LABEL = 5


def prepare_data(df, text_columns, label_column):
    """Join the chosen text columns into one string and drop unusable rows."""
    data = pd.DataFrame()
    data["text"] = (
        df[text_columns].fillna("").astype(str).agg(" ".join, axis=1).str.strip()
    )
    data["label"] = df[label_column].astype(str).str.strip()
    data = data[(data["text"] != "") & (data["label"] != "") & (data["label"].str.lower() != "nan")]
    return data.reset_index(drop=True)


def check_data(data):
    """Return a list of problems that stop training (empty if data is usable)."""
    problems = []
    if len(data) < MIN_ROWS:
        problems.append(f"At least {MIN_ROWS} labelled rows are needed (found {len(data)}).")
    counts = data["label"].value_counts()
    if len(counts) < 2:
        problems.append("The label column needs at least two different priority values.")
    small = counts[counts < MIN_ROWS_PER_LABEL]
    if len(small):
        names = ", ".join(f"{k} ({v})" for k, v in small.items())
        problems.append(
            f"Each label needs at least {MIN_ROWS_PER_LABEL} examples. Too few: {names}."
        )
    return problems


def train_model(data, test_size=0.2, random_state=42):
    """Train TF-IDF + Linear SVM. Returns (bundle, metrics, report_df)."""
    x_train, x_test, y_train, y_test = train_test_split(
        data["text"],
        data["label"],
        test_size=test_size,
        random_state=random_state,
        stratify=data["label"],
    )

    vectorizer = TfidfVectorizer(
        max_features=30000, ngram_range=(1, 2), stop_words="english", sublinear_tf=True
    )
    x_train_vec = vectorizer.fit_transform(x_train)
    x_test_vec = vectorizer.transform(x_test)

    model = LinearSVC(C=0.1, class_weight="balanced", random_state=random_state)
    model.fit(x_train_vec, y_train)
    predictions = model.predict(x_test_vec)

    metrics = {
        "rows": int(len(data)),
        "test_rows": int(len(y_test)),
        "accuracy": round(float(accuracy_score(y_test, predictions)), 3),
        "macro_f1": round(float(f1_score(y_test, predictions, average="macro")), 3),
        "weighted_f1": round(float(f1_score(y_test, predictions, average="weighted")), 3),
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }

    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
    report_df = (
        pd.DataFrame(report)
        .T.drop(index=["accuracy", "macro avg", "weighted avg"], errors="ignore")
        .rename(columns={"f1-score": "f1", "support": "examples"})
    )

    # Refit on all rows so the saved model learns from every example.
    final_vectorizer = TfidfVectorizer(
        max_features=30000, ngram_range=(1, 2), stop_words="english", sublinear_tf=True
    )
    final_model = LinearSVC(C=0.1, class_weight="balanced", random_state=random_state)
    final_model.fit(final_vectorizer.fit_transform(data["text"]), data["label"])

    bundle = {
        "model": final_model,
        "vectorizer": final_vectorizer,
        "classes": list(final_model.classes_),
    }
    return bundle, metrics, report_df
