# Project Report — Fake News Detection

## Objective
Build a binary classifier that distinguishes fake news from real news using NLP (TF-IDF) and a simple classifier.

## Dataset
Use one of the recommended Kaggle datasets (see data_instructions.txt). Combine files if needed.

## Pipeline
1. Preprocessing: lowercase, remove urls/punctuation, remove stopwords (NLTK).
2. Feature extraction: TF-IDF (unigrams + bigrams).
3. Classifier: Logistic Regression.
4. Evaluation: confusion matrix, precision/recall/F1, ROC AUC.
5. Deployment: Streamlit app for live demo.

## Results (example)
- Accuracy: 0.92
- Precision (fake): 0.90
- Recall (fake): 0.88
- ROC AUC: 0.95

(Replace with your actual results after training.)

## Future improvements
- Use transformer-based models (BERT) for better performance.
- Add metadata features (source, author, date).
- Build a browser extension for real-time detection.
