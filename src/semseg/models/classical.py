"""Scikit-learn models."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _scaled(estimator):
    return make_pipeline(StandardScaler(), estimator)


CLASSICAL = {
    "logreg": lambda seed, **p: _scaled(LogisticRegression(random_state=seed, **p)),
    "rf": lambda seed, **p: RandomForestClassifier(random_state=seed, **p),
    "mlp": lambda seed, **p: _scaled(MLPClassifier(random_state=seed, **p)),
}
