from src.preprocess import clean_text


def test_lowercase_and_punctuation():
    assert clean_text("HELLO!!!") == clean_text("hello")


def test_stopwords_removed():
    out = clean_text("this is the winner of the prize").split()
    assert "the" not in out and "is" not in out


def test_stemming():
    assert clean_text("prizes") == clean_text("prize")


def test_url_and_numbers_masked():
    out = clean_text("Call 0800123456 or visit http://spam.example.com now")
    assert "numtoken" in out and "urltoken" in out
    assert "0800123456" not in out
