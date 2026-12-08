from semseg.features import PIXEL, feature_kind
from semseg.models.classical import CLASSICAL


def _cnn(seed, **params):
    from semseg.models.cnn import PatchCNN

    return PatchCNN(seed=seed, **params)


def _unet(seed, **params):
    from semseg.models.unet import UNet

    return UNet(seed=seed, **params)


MODELS = {**CLASSICAL, "cnn": _cnn, "unet": _unet}


def build_model(name: str, params: dict | None = None, *, seed: int):
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}. Available: {sorted(MODELS)}")
    return MODELS[name](seed, **(params or {}))


def input_kind(model) -> str:
    """Kind of feature a model is fitted on; models without the attribute are pixel models"""
    return getattr(model, "input_kind", PIXEL)


def check_compatible(model, feature_name: str) -> None:
    """Raise if the model cannot consume the given feature"""
    expected, actual = input_kind(model), feature_kind(feature_name)
    if expected != actual:
        raise ValueError(
            f"{type(model).__name__} needs {expected} features, but "
            f"{feature_name!r} produces {actual} features."
        )
