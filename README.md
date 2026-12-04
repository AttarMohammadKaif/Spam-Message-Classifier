# Spam Message Classifier

A small end-to-end project that classifies SMS/email text as spam or not spam. It covers the usual pipeline: cleaning text, TF-IDF features, comparing two models, saving the best one, and serving it behind a Flask REST API.

**Stack:** Python, scikit-learn, NLTK, TF-IDF, Naive Bayes, Logistic Regression, Flask, joblib

## What it does

1. **Preprocessing** (`src/preprocess.py`): lowercase, replace URLs and numbers with placeholder tokens, remove punctuation, drop English stop words (NLTK), and stem with the Porter stemmer.
2. **Features:** TF-IDF on unigrams and bigrams (`min_df=2`, sublinear tf).
3. **Models** (`src/train.py`): Multinomial Naive Bayes and Logistic Regression, trained on a stratified 80/20 split.
4. **Evaluation:** accuracy, precision, recall and F1 for the spam class, plus a confusion matrix image for each model.
5. **Model selection:** the model with the higher spam-class F1 is saved with joblib. The TF-IDF vectorizer is part of the saved pipeline, so the API only needs the cleaned text.
6. **API** (`app.py`): `POST /predict` takes JSON and returns the label and a confidence score.

## Project structure

```
spam-classifier/
├── app.py                 # Flask API
├── requirements.txt
├── src/
│   ├── preprocess.py      # clean_text()
│   └── train.py           # training + evaluation script
├── tests/                 # pytest tests (preprocessing + API)
├── postman/               # Postman collection
├── data/                  # put the dataset here (not tracked)
├── models/                # saved model (not tracked)
└── reports/               # metrics + confusion matrices written by train.py
```

## Setup

```bash
git clone <your-repo-url>
cd spam-classifier
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The NLTK stop word list is downloaded automatically the first time it is needed.

Download the SMS Spam Collection dataset and place it in `data/` (see `data/README.md` for links).

## Train

```bash
python -m src.train --data data/SMSSpamCollection
```

This prints a classification report and confusion matrix for both models, then writes:

- `models/spam_model.joblib`
- `reports/metrics.csv`, `reports/best_model.json`
- `reports/*_confusion_matrix.png`

### Results

Run the script and paste your own numbers here (they are in `reports/metrics.csv`):

| Model               | Accuracy | Precision | Recall | F1 |
|---------------------|----------|-----------|--------|----|
| Naive Bayes         |          |           |        |    |
| Logistic Regression |          |           |        |    |

The dataset is imbalanced (far more ham than spam), so accuracy alone is misleading. Precision and recall on the spam class matter more: a false positive means a real message gets flagged, a false negative means spam gets through.

## Run the API

```bash
python app.py
```

The server starts on `http://127.0.0.1:5000`. To use a different model file, set `MODEL_PATH`.

### Endpoints

`GET /health`

```json
{"status": "ok"}
```

`POST /predict`

Request:

```json
{"message": "WINNER!! You have won a free prize. Call 09061701461 now to claim."}
```

Response:

```json
{
  "prediction": "spam",
  "is_spam": true,
  "confidence": 0.97
}
```

`confidence` is the model's probability for the predicted class. The example values above are illustrative; real output depends on the trained model.

Invalid input (missing `message`, empty string, non-string, bad JSON) returns `400` with an `error` field.

curl:

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"message": "Are we still meeting for lunch tomorrow?"}'
```

### Postman

Import `postman/spam_classifier.postman_collection.json`, start the server, and run the requests. The collection includes a spam example, a normal message, a health check, and a bad-input case.

## Tests

```bash
pytest
```

The API tests train a tiny throwaway model, so they run without the real dataset.

## Limitations and ideas

- Trained on English SMS messages from one dataset, so it may not transfer well to long emails or other languages.
- Placeholder tokens for URLs and numbers help here, but a modern spammer can easily change style; the model would need retraining on newer data.
- Possible next steps: cross-validation and hyperparameter search, a threshold tuned for precision, a Dockerfile, and running behind gunicorn instead of the Flask dev server.
