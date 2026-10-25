import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

SEED = 42
VALIDATION_RECALL = 0.85
MIN_TEST_RECALL = 0.80
MIN_TEST_PRECISION = 0.70


def split_corpus(corpus: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    strata = corpus["source"] + ":" + corpus["label"].astype(str)
    train, rest = train_test_split(corpus, test_size=0.4, stratify=strata, random_state=SEED)
    rest_strata = rest["source"] + ":" + rest["label"].astype(str)
    validation, test = train_test_split(rest, test_size=0.5, stratify=rest_strata, random_state=SEED)
    return train, validation, test


def fit_model(train: pd.DataFrame, validation: pd.DataFrame):
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2),
        LogisticRegression(max_iter=1000, random_state=SEED),
    )
    model.fit(train["text"], train["label"])
    scores = negative_scores(model, validation["text"])
    precision, recall, thresholds = precision_recall_curve(1 - validation["label"], scores)
    eligible = np.flatnonzero(recall[:-1] >= VALIDATION_RECALL)
    best = eligible[np.argmax(precision[eligible])]
    return model, float(thresholds[best])


def majority_predictions(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    dummy = DummyClassifier(strategy="most_frequent").fit(train[["source"]], train["label"])
    return dummy.predict(test[["source"]])


def negative_scores(model, texts: pd.Series) -> np.ndarray:
    column = list(model.classes_).index(0)
    return model.predict_proba(texts)[:, column]


def score_reviews(reviews: pd.DataFrame, model, threshold: float) -> pd.DataFrame:
    scores = negative_scores(model, reviews["text"])
    return reviews.assign(negative_score=scores, prediction=np.where(scores >= threshold, 0, 1))
