from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def _scaled(estimator):
    return make_pipeline(StandardScaler(), estimator)


MODELS = {
    "logreg": lambda seed, **p: _scaled(LogisticRegression(random_state=seed, **p)),
    "rf": lambda seed, **p: RandomForestClassifier(random_state=seed, **p),
    "svm": lambda seed, **p: _scaled(CalibratedClassifierCV(SVC(**p), ensemble=False)),
    "mlp": lambda seed, **p: _scaled(MLPClassifier(random_state=seed, **p)),
}


def build_model(name: str, params: dict | None = None, *, seed: int):
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}. Available: {sorted(MODELS)}")
    return MODELS[name](seed, **(params or {}))
