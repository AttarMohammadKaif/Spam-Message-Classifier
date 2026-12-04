import joblib
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from app import create_app
from src.preprocess import clean_text

HAM = ["are we still meeting for lunch", "call me when you get home",
       "see you at the office tomorrow", "can you send me the notes"]
SPAM = ["win a free prize now claim", "free entry urgent cash prize",
        "claim your free reward call now", "urgent you won cash prize"]


@pytest.fixture()
def client(tmp_path):
    texts = [clean_text(t) for t in HAM + SPAM]
    labels = [0] * len(HAM) + [1] * len(SPAM)
    pipe = Pipeline([("tfidf", TfidfVectorizer()), ("clf", MultinomialNB())])
    pipe.fit(texts, labels)
    path = tmp_path / "m.joblib"
    joblib.dump(pipe, path)
    return create_app(str(path)).test_client()


def test_health(client):
    assert client.get("/health").get_json() == {"status": "ok"}


def test_spam_prediction(client):
    r = client.post("/predict", json={"message": "WIN a free cash prize now!!!"})
    data = r.get_json()
    assert r.status_code == 200
    assert data["is_spam"] is True
    assert 0.5 <= data["confidence"] <= 1


def test_ham_prediction(client):
    r = client.post("/predict", json={"message": "can you call me tomorrow"})
    assert r.get_json()["prediction"] == "not spam"


@pytest.mark.parametrize("payload", [{}, {"message": ""}, {"message": 123}, {"msg": "hi"}])
def test_bad_input(client, payload):
    assert client.post("/predict", json=payload).status_code == 400


def test_not_json(client):
    assert client.post("/predict", data="hello").status_code == 400
