"""CNN on the raw patch, optionally with the (x, y) position joined before the head."""

import keras
import numpy as np
from keras import layers
from sklearn.utils.class_weight import compute_class_weight

from semseg.features import PIXEL


class PatchCNN:
    """scikit-learn-style interface: fit / predict_proba / classes_.

    Expects flat `patch` features, plus (x, y) when use_position=True.
    """

    classes_ = np.array([0, 1])
    input_kind = PIXEL
    uses_validation = True  # train.py passes validation_data to fit()

    def __init__(
        self,
        patch_size: int,
        use_position: bool = False,
        epochs: int = 30,
        batch_size: int = 256,
        patience: int = 5,
        learning_rate: float = 0.001,
        lr_patience: float = 4,
        seed: int = 0,
    ):
        self.patch_size = patch_size
        self.use_position = use_position
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.learning_rate = learning_rate
        self.lr_patience = lr_patience
        self.seed = seed
        self.model = None
        self.history_ = {}

    def _inputs(self, X):
        """Flat features -> (N, H, W, 3), plus (N, 2) positions if used."""
        X = np.asarray(X)
        n = self.patch_size**2 * 3
        if X.shape[1] != n + 2 * self.use_position:
            raise ValueError(
                f"Expected {n + 2 * self.use_position} features, got {X.shape[1]}. "
                "Use features=patch_xy with position, features=patch without."
            )
        patches = X[:, :n].reshape(-1, self.patch_size, self.patch_size, 3)
        return [patches, X[:, n:]] if self.use_position else patches

    def _build(self):
        keras.utils.set_random_seed(self.seed)
        patch = keras.Input((self.patch_size, self.patch_size, 3))
        x = patch
        for filters in (32, 64):
            x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
            x = layers.Conv2D(filters, 3, activation="relu")(x)
            x = layers.MaxPooling2D(2)(x)
            x = layers.Dropout(0.25)(x)
        x = layers.Flatten()(x)

        inputs = patch
        if self.use_position:
            position = keras.Input((2,))
            x = layers.Concatenate()([x, position])
            inputs = [patch, position]

        x = layers.Dense(128, activation="relu")(x)
        x = layers.Dropout(0.5)(x)
        model = keras.Model(inputs, layers.Dense(1, activation="sigmoid")(x))
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss="binary_crossentropy",
            metrics=[
                keras.metrics.AUC(curve="ROC", name="roc_auc"),
                keras.metrics.AUC(curve="PR", name="pr_auc"),
            ],
        )
        return model

    def fit(self, X, y, validation_data):
        X_val, y_val = validation_data
        self.model = self._build()
        weights = compute_class_weight("balanced", classes=self.classes_, y=y)
        history = self.model.fit(
            self._inputs(X),
            np.asarray(y, dtype=np.float32),
            validation_data=(self._inputs(X_val), np.asarray(y_val, dtype=np.float32)),
            epochs=self.epochs,
            batch_size=self.batch_size,
            class_weight=dict(enumerate(weights)),
            callbacks=[
                keras.callbacks.ReduceLROnPlateau(
                    monitor="val_pr_auc",
                    mode="max",
                    factor=0.5,
                    patience=self.lr_patience,
                    min_lr=1e-6,
                ),
                keras.callbacks.EarlyStopping(
                    monitor="val_pr_auc",
                    mode="max",
                    patience=self.patience,
                    restore_best_weights=True,
                ),
            ],
            verbose=2,
        )
        self.history_ = {k: [float(v) for v in vs] for k, vs in history.history.items()}
        return self

    def predict_proba(self, X):
        p = self.model.predict(self._inputs(X), batch_size=1024, verbose=0).ravel()
        return np.column_stack((1 - p, p))

    # Keras models don't pickle reliably, so joblib stores the weights only.
    def __getstate__(self):
        return {**self.__dict__, "model": None, "weights": self.model.get_weights()}

    def __setstate__(self, state):
        weights = state.pop("weights")
        self.__dict__.update(state)
        self.model = self._build()
        self.model.set_weights(weights)
