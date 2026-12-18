
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import re

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, ConfusionMatrixDisplay
)

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)

print("TASK 2 - SUPPORT TICKET CLASSIFICATION")

files = list(DATA_DIR.glob("*.csv"))
if not files:
    raise FileNotFoundError("Place the downloaded ticket CSV inside data folder.")

df = pd.read_csv(files[0])
df.columns = [c.strip() for c in df.columns]

def find_column(possible_names):
    lookup = {c.lower().strip(): c for c in df.columns}
    for name in possible_names:
        if name.lower() in lookup:
            return lookup[name.lower()]
    return None

subject_col = find_column(["Ticket Subject", "Subject"])
description_col = find_column(["Ticket Description", "Description", "Ticket Text"])
category_col = find_column(["Ticket Type", "Category", "Ticket Category"])
priority_col = find_column(["Ticket Priority", "Priority"])

if description_col is None or category_col is None or priority_col is None:
    print("Available columns:", df.columns.tolist())
    raise ValueError(
        "Required columns not found. Check the dataset columns before continuing."
    )

if subject_col:
    df["combined_text"] = (
        df[subject_col].fillna("").astype(str) + " " +
        df[description_col].fillna("").astype(str)
    )
else:
    df["combined_text"] = df[description_col].fillna("").astype(str)

df["combined_text"] = df["combined_text"].apply(
    lambda x: re.sub(r"\s+", " ", x.lower()).strip()
)

df[category_col] = df[category_col].astype(str).str.strip()
df[priority_col] = df[priority_col].astype(str).str.strip().str.title()

df = df[
    (df["combined_text"] != "") &
    (df[category_col] != "") &
    (df[priority_col] != "")
].copy()

df[priority_col] = df[priority_col].replace({"Critical": "High"})
df = df[df[priority_col].isin(["High", "Medium", "Low"])]

def train_and_evaluate(target, label):
    data = df[["combined_text", target]].dropna()
    if data[target].nunique() < 2:
        print(f"Not enough classes for {label}. Skipping.")
        return None

    counts = data[target].value_counts()
    data = data[data[target].isin(counts[counts >= 2].index)]

    X_train, X_test, y_train, y_test = train_test_split(
        data["combined_text"],
        data[target],
        test_size=0.2,
        random_state=42,
        stratify=data[target]
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english",
            max_features=5000,
            ngram_range=(1, 2)
        )),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(f"\n{label} Evaluation")
    print("Accuracy:", round(accuracy_score(y_test, predictions), 4))
    print(classification_report(y_test, predictions, zero_division=0))

    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, xticks_rotation=45
    )
    plt.title(f"{label} Confusion Matrix")
    plt.tight_layout()
    plt.savefig(OUT / f"{label.lower()}_confusion_matrix.png")
    plt.close()

    return model

category_model = train_and_evaluate(category_col, "Category")
priority_model = train_and_evaluate(priority_col, "Priority")

df[["combined_text", category_col, priority_col]].to_csv(
    OUT / "cleaned_tickets.csv", index=False
)

print("\nSaved files in outputs folder:")
print("cleaned_tickets.csv")
print("category_confusion_matrix.png")
print("priority_confusion_matrix.png")
print("\nTask 2 completed.")
