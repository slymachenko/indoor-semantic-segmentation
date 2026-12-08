"""Fully convolutional U-Net for binary segmentation of RGB images."""

import keras
import numpy as np
from keras import layers

from semseg.features import IMAGE


class UNet:
    """Fully convolutional U-Net architecture for binary image segmentation.

    The model accepts image batches shaped (N, H, W, 3) and produces per-pixel
    probabilities shaped (N, H, W, 1). Height and width must be divisible by 4.
    """

    classes_ = np.array([0, 1])
    uses_validation = True  # train.py passes validation_data to fit()
    input_kind = IMAGE

    def __init__(
        self,
        epochs: int = 30,
        batch_size: int = 4,
        patience: int = 10,
        learning_rate: float = 0.001,
        lr_patience: float = 4,
        seed: int = 0,
    ):
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.learning_rate = learning_rate
        self.lr_patience = lr_patience
        self.seed = seed
        self.model = None
        self.history_ = {}

    def _inputs(self, X):
        """Validate an RGB image batch for the fully convolutional model"""
        X = np.asarray(X)
        if X.ndim != 4 or X.shape[-1] != 3:
            raise ValueError(f"Expected input shape (N, H, W, 3), got {X.shape}.")
        if X.shape[1] % 4 != 0 or X.shape[2] % 4 != 0:
            raise ValueError(
                f"Image height and width must be divisible by 4, got {X.shape[1:3]}."
            )
        return X

    def _build(self):
        keras.utils.set_random_seed(self.seed)
        input_layer = keras.Input(shape=(None, None, 3), name="input")
        # Encoder: first block
        x = layers.Conv2D(
            filters=4, kernel_size=(3, 3), padding="same", activation="relu"
        )(input_layer)
        x = layers.BatchNormalization()(x)
        x = layers.SeparableConv2D(
            filters=8, kernel_size=(3, 3), padding="same", activation="relu"
        )(x)
        x = layers.BatchNormalization()(x)
        x1 = x
        # Second block
        x = layers.MaxPooling2D(2)(x)
        x = layers.SeparableConv2D(
            filters=16, kernel_size=(3, 3), padding="same", activation="relu"
        )(x)
        x = layers.BatchNormalization()(x)
        x2 = x
        # Bottleneck
        x = layers.MaxPooling2D(2)(x)
        x = layers.SeparableConv2D(
            filters=32, kernel_size=(3, 3), padding="same", activation="relu"
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.SeparableConv2D(
            filters=32, kernel_size=(3, 3), padding="same", activation="relu"
        )(x)
        x = layers.BatchNormalization()(x)
        # Decoder: upsampling and concatenation
        x = layers.UpSampling2D(2)(x)
        x = layers.Concatenate()([x, x2])  # Skip connections
        x = layers.SeparableConv2D(
            filters=32, kernel_size=(3, 3), padding="same", activation="relu"
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.UpSampling2D(2)(x)
        x = layers.Concatenate()([x, x1])  # Skip connections
        x = layers.SeparableConv2D(
            filters=32, kernel_size=(3, 3), padding="same", activation="relu"
        )(x)
        x = layers.BatchNormalization()(x)
        # Head
        x = layers.Conv2D(
            filters=128, kernel_size=(1, 1), padding="same", activation="relu"
        )(x)
        x = layers.Conv2D(
            filters=1, kernel_size=(1, 1), padding="same", activation="sigmoid"
        )(x)

        model = keras.Model(input_layer, x)
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss="binary_crossentropy",
            weighted_metrics=[
                keras.metrics.AUC(curve="ROC", name="roc_auc"),
                keras.metrics.AUC(curve="PR", name="pr_auc"),
            ],
        )
        return model

    def fit(self, train_data, *, validation_data):
        self.model = self._build()
        history = self.model.fit(
            train_data,
            validation_data=validation_data,
            epochs=self.epochs,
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
        X = self._inputs(X)
        chunks = [
            self.model(X[i : i + self.batch_size], training=False).numpy()[..., 0]
            for i in range(0, len(X), self.batch_size)
        ]
        return np.concatenate(chunks, axis=0)

    # Keras models don't pickle reliably, so joblib stores the weights only.
    def __getstate__(self):
        return {**self.__dict__, "model": None, "weights": self.model.get_weights()}

    def __setstate__(self, state):
        weights = state.pop("weights")
        self.__dict__.update(state)
        self.model = self._build()
        self.model.set_weights(weights)
