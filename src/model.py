"""Part C: a recency rule against one regularised logistic regression."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .backtest import FEATURES

RECENCY_BINS = [-1, 7, 14, 30, 45, 60, 90, 120, 181]


class RecencyRule:
    """Past churn rate of customers who had been quiet for a similar time."""

    def fit(self, train):
        b = pd.cut(train.recency, RECENCY_BINS, labels=False)
        self.rate = train.churned.groupby(b).mean()
        self.overall = train.churned.mean()
        return self

    def predict(self, df):
        b = pd.cut(df.recency, RECENCY_BINS, labels=False)
        return b.map(self.rate).fillna(self.overall).to_numpy()


class ChurnModel:
    """L2 logistic regression, scikit-learn's default strength. Not tuned on any test window."""

    def fit(self, train):
        self.pipe = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
        self.pipe.fit(train[FEATURES], train.churned)
        return self

    def predict(self, df):
        return self.pipe.predict_proba(df[FEATURES])[:, 1]

    def coefficients(self):
        return pd.Series(self.pipe[-1].coef_[0], index=FEATURES).sort_values()


def score(y, p, rank=None):
    rank = p if rank is None else rank
    return {"pr_auc": average_precision_score(y, rank), "roc_auc": roc_auc_score(y, rank),
            "brier": brier_score_loss(y, p)}


def reliability(y, p, bins=10):
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    return (pd.DataFrame({"bin": q, "predicted": np.asarray(p), "actual": np.asarray(y)})
            .groupby("bin").agg(predicted=("predicted", "mean"), actual=("actual", "mean"),
                                customers=("actual", "size")).reset_index())
