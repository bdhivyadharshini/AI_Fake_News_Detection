import json
import re
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix


PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "portable_model"


# Load saved metadata
with open(MODEL_DIR / "metadata.json", "r", encoding="utf-8") as file:
    metadata = json.load(file)

vocabulary = metadata["vocabulary"]
stop_words = set(metadata["stop_words"])
ngram_range = metadata["ngram_range"]
token_pattern = metadata["token_pattern"]


# Load saved trained weights
weights = np.load(MODEL_DIR / "weights.npz")

idf = weights["idf"]
logistic_coef = weights["logistic_coef"]
logistic_intercept = weights["logistic_intercept"]
sgd_coef = weights["sgd_coef"]
sgd_intercept = weights["sgd_intercept"]


# Validate model dimensions
if len(vocabulary) != len(idf):
    raise ValueError("Vocabulary and IDF dimensions do not match.")

if logistic_coef.shape[1] != len(vocabulary):
    raise ValueError("Logistic Regression dimensions do not match.")

if sgd_coef.shape[1] != len(vocabulary):
    raise ValueError("SGD dimensions do not match.")


TOKEN_REGEX = re.compile(token_pattern)


def transform_text(text):
    """Convert text into the saved TF-IDF feature representation."""

    text = str(text).lower()
    tokens = TOKEN_REGEX.findall(text)

    tokens = [
        token for token in tokens
        if token not in stop_words
    ]

    features = {}

    min_n, max_n = ngram_range

    for n in range(min_n, max_n + 1):
        for i in range(len(tokens) - n + 1):
            term = " ".join(tokens[i:i + n])

            if term in vocabulary:
                index = vocabulary[term]
                features[index] = features.get(index, 0) + 1

    if not features:
        return csr_matrix(
            (1, len(vocabulary)),
            dtype=np.float64
        )

    indices = np.array(list(features.keys()))
    counts = np.array(list(features.values()), dtype=np.float64)

    values = counts * idf[indices]

    norm = np.sqrt(np.sum(values ** 2))

    if norm > 0:
        values = values / norm

    return csr_matrix(
        (values, (np.zeros(len(indices)), indices)),
        shape=(1, len(vocabulary))
    )


def predict_news(news_text):
    """Predict news using Logistic Regression and SGD."""

    if not isinstance(news_text, str) or not news_text.strip():
        raise ValueError("Please enter a valid news article.")

    X = transform_text(news_text)

    # Calculate model decision scores
    logistic_decision = float(
        X.dot(logistic_coef.T)[0, 0]
        + logistic_intercept[0]
    )

    sgd_decision = float(
        X.dot(sgd_coef.T)[0, 0]
        + sgd_intercept[0]
    )

    # Convert decision scores into class predictions
    # Positive score = class 1
    # Negative score = class 0
    logistic_prediction = int(logistic_decision >= 0)
    sgd_prediction = int(sgd_decision >= 0)

    # WELFake dataset label mapping
    # 0 = REAL NEWS
    # 1 = FAKE NEWS
    prediction = (
        "REAL NEWS"
        if logistic_prediction == 0
        else "FAKE NEWS"
    )

    logistic_score = logistic_decision
    sgd_score = sgd_decision

    return (
        prediction,
        logistic_prediction,
        sgd_prediction,
        logistic_score,
        sgd_score
    )