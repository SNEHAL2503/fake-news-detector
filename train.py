"""Train your own fake news model.

Put Fake.csv and True.csv (ISOT dataset from Kaggle) inside the data/ folder.
Run:  python train.py
"""
import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from preprocess import clean_text

DATA_DIR = "data"
MODEL_PATH = os.path.join("model", "fake_news_model.joblib")


def load_data() -> pd.DataFrame:
    fake = pd.read_csv(os.path.join(DATA_DIR, "Fake.csv"))
    true = pd.read_csv(os.path.join(DATA_DIR, "True.csv"))
    fake["label"] = 0   # 0 = fake
    true["label"] = 1   # 1 = real
    df = pd.concat([fake, true], ignore_index=True)
    df["content"] = df["title"].fillna("") + " " + df["text"].fillna("")
    df = df.drop_duplicates(subset="content")
    return df.sample(frac=1, random_state=42).reset_index(drop=True)


def main():
    print("Loading data...")
    df = load_data()
    print(f"Total articles: {len(df)}")

    print("Cleaning text (1-2 minutes)...")
    df["clean"] = df["content"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["label"], test_size=0.2,
        random_state=42, stratify=df["label"])

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Naive Bayes": MultinomialNB(),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, n_jobs=-1, random_state=42),
    }

    best_name, best_pipe, best_f1 = None, None, -1
    for name, clf in candidates.items():
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=30000, ngram_range=(1, 2),
                                      min_df=5, max_df=0.8)),
            ("clf", clf),
        ])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        acc = accuracy_score(y_test, pred)
        f1 = f1_score(y_test, pred)
        print(f"\n=== {name} ===")
        print(f"Accuracy: {acc:.4f} | F1: {f1:.4f}")
        print("Confusion matrix [[TN FP] [FN TP]]:")
        print(confusion_matrix(y_test, pred))
        print(classification_report(y_test, pred,
                                    target_names=["Fake", "Real"]))
        if f1 > best_f1:
            best_name, best_pipe, best_f1 = name, pipe, f1

    os.makedirs("model", exist_ok=True)
    joblib.dump(best_pipe, MODEL_PATH)
    print(f"\nBest model: {best_name} (F1 = {best_f1:.4f})")
    print(f"Saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
