"""AI Based Fake News Detection System - command line app.
Run:  python app.py
"""
import os
import joblib

from preprocess import clean_text
import train

MODEL_PATH = train.MODEL_PATH
UNCERTAIN_BELOW = 0.65   # below this confidence, we say "not sure"


def load_model():
    if not os.path.exists(MODEL_PATH):
        print("No trained model found. Train one first (option 2).")
        return None
    return joblib.load(MODEL_PATH)


def predict(model, text: str):
    cleaned = clean_text(text)
    if len(cleaned.split()) < 5:
        print("Text too short. Please enter a longer headline/article.")
        return
    proba = model.predict_proba([cleaned])[0]   # [P(fake), P(real)]
    label = int(proba.argmax())
    confidence = proba[label]

    print("\n" + "-" * 45)
    if confidence < UNCERTAIN_BELOW:
        print("Result    : UNCERTAIN - please verify from trusted sources")
    else:
        print("Result    :", "LIKELY REAL" if label == 1 else "LIKELY FAKE")
    print(f"Confidence: {confidence * 100:.1f}%")
    print(f"Fake: {proba[0] * 100:.1f}% | Real: {proba[1] * 100:.1f}%")
    print("-" * 45)
    print("Note: This is a prediction based on writing patterns,")
    print("not a fact-check. Always verify important news.\n")


def read_article() -> str:
    print("Enter headline/article (finish with an empty line):")
    lines = []
    while True:
        line = input()
        if not line.strip():
            break
        lines.append(line)
    return " ".join(lines)


def main():
    model = load_model()
    while True:
        print("\n=== AI Based Fake News Detection System ===")
        print("1. Check a news headline/article")
        print("2. Train / retrain model")
        print("3. Exit")
        choice = input("Choose: ").strip()

        if choice == "1":
            if model is None:
                model = load_model()
            if model is not None:
                predict(model, read_article())
        elif choice == "2":
            try:
                train.main()
                model = load_model()
            except FileNotFoundError:
                print("Fake.csv / True.csv not found in data/ folder.")
        elif choice == "3":
            break
        else:
            print("Invalid choice.")


if __name__ == "__main__":
    main()
