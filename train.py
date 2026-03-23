import argparse
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.pipeline import Pipeline
import joblib
from utils import clean_text

def load_data(path):
    df = pd.read_csv(path)

    if 'label' not in df.columns:
        if 'target' in df.columns:
            df.rename(columns={'target': 'label'}, inplace=True)
        elif 'truth' in df.columns:
            df.rename(columns={'truth': 'label'}, inplace=True)

    if 'text' not in df.columns:
        if 'title' in df.columns:
            df['text'] = df['title'].fillna('') + ' ' + df.get('text', '').fillna('')
        else:
            df['text'] = df.iloc[:,0].astype(str)

    df = df[['text', 'label']].dropna()
    return df

def main(args):
    df = load_data(args.data_path)
    df['text'] = df['text'].apply(clean_text)

    df['label'] = df['label'].astype(str).str.strip().str.lower()
    df['label'] = df['label'].map({'fake': 1, 'true': 0, '1': 1, '0': 0, 'false': 1})

    df = df.dropna()

    X = df['text']
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                        stratify=y, random_state=42)

    pipe = Pipeline([
        ('vect', TfidfVectorizer(max_features=20000, ngram_range=(1,2))),
        ('clf', LogisticRegression(max_iter=2000))
    ])

    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:,1]

    print("Classification Report:")
    print(classification_report(y_test, preds))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, preds))
    print("ROC AUC:", roc_auc_score(y_test, proba))

    joblib.dump(pipe, args.model_out)
    print("✅ Model saved to", args.model_out)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', required=True)
    parser.add_argument('--model_out', default='models/model.pkl')
    args = parser.parse_args()

    from pathlib import Path
    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)

    main(args)
