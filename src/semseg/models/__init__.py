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
