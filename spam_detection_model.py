# spam_detection_model.py
import pandas as pd
import json
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

CSV_PATH = "spam.csv"

def load_dataset(path):
    # try common encodings and common column names
    encodings = ['latin1', 'utf-8', 'cp1252']
    for e in encodings:
        try:
            df = pd.read_csv(path, encoding=e)
            break
        except Exception:
            df = None
    if df is None:
        raise RuntimeError("Could not read CSV. Check path/encoding.")

    # pick likely columns
    if {'Category', 'Message'}.issubset(df.columns):
        df = df[['Category', 'Message']].copy()
        df.columns = ['label', 'text']
    elif {'v1', 'v2'}.issubset(df.columns):
        df = df[['v1', 'v2']].copy()
        df.columns = ['label', 'text']
    else:
        # fallback to first two columns
        df = df.iloc[:, :2]
        df.columns = ['label', 'text']

    df.dropna(inplace=True)
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})
    df = df[df['label'].isin([0,1])]
    return df

def train_and_save():
    df = load_dataset(CSV_PATH)
    X = df['text']
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = MultinomialNB()
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)

    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred).tolist()

    metrics = {
        "accuracy": acc,
        "classification_report": report,
        "confusion_matrix": cm,
        "n_train": len(X_train),
        "n_test": len(X_test)
    }

    # save artifacts
    os.makedirs("models", exist_ok=True)
    pickle.dump(model, open("models/spam_model.pkl", "wb"))
    pickle.dump(vectorizer, open("models/vectorizer.pkl", "wb"))

    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("Training complete.")
    print(f"Accuracy: {acc:.4f}")
    print("Saved: models/spam_model.pkl, models/vectorizer.pkl, metrics.json")

if __name__ == "__main__":
    train_and_save()
s