"""Train a LIGHT model (Logistic Regression only) for GitHub / Streamlit Cloud.
The saved file is only a few MB, so it fits on GitHub.

Run:  python train_small.py
"""
import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

import train
from preprocess import clean_text


def main():
    print("Loading data...")
    df = train.load_data()
    print("Cleaning text (1-2 minutes)...")
    df["clean"] = df["content"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["label"], test_size=0.2,
        random_state=42, stratify=df["label"])

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2),
                                  min_df=5, max_df=0.8)),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    pipe.fit(X_train, y_train)

    pred = pipe.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, pred):.4f}")
    print(classification_report(y_test, pred, target_names=["Fake", "Real"]))

    # remove a big unused attribute to keep the file small
    if hasattr(pipe.named_steps["tfidf"], "stop_words_"):
        pipe.named_steps["tfidf"].stop_words_ = None

    os.makedirs("model", exist_ok=True)
    joblib.dump(pipe, train.MODEL_PATH, compress=3)
    size_mb = os.path.getsize(train.MODEL_PATH) / (1024 * 1024)
    print(f"Saved to {train.MODEL_PATH} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
