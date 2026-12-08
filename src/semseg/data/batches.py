import math
from collections.abc import Callable, Sequence

import keras
import numpy as np

from semseg.data.augmentation import hflip as hflip_pair
from semseg.data.preprocessing import segmentation_targets


class SegmentationBatches(keras.utils.PyDataset):
    """Keras batches of dense segmentation data: (images, targets, sample_weight).

    With `hflip=True` every image is served twice: as is and mirrored.
    `featurize(image)` is an image feature extractor returning (H, W, C). Targets
    and weights are (H, W, 1); weights are 0 on `ignore_index` pixels.
    """

    def __init__(
        self,
        dataset,
        indices: Sequence[int],
        target_class_ids: Sequence[int],
        featurize: Callable,
        *,
        batch_size: int = 1,
        ignore_index: int | None = 0,
        shuffle: bool = False,
        seed: int = 0,
        hflip: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        self.dataset = dataset
        self.indices = np.array(indices, dtype=int)
        self.flips = np.zeros(len(self.indices), dtype=bool)
        if hflip:
            self.indices = np.repeat(self.indices, 2)
            self.flips = np.tile([False, True], len(indices))
        self.target_class_ids = target_class_ids
        self.featurize = featurize
        self.batch_size = batch_size
        self.ignore_index = ignore_index
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self._shuffle()

    def _shuffle(self) -> None:
        if self.shuffle:
            order = self.rng.permutation(len(self.indices))
            self.indices, self.flips = self.indices[order], self.flips[order]

    def __len__(self) -> int:
        return math.ceil(len(self.indices) / self.batch_size)

    def __getitem__(self, idx: int):
        batch = slice(idx * self.batch_size, (idx + 1) * self.batch_size)
        xs, ys, ws = [], [], []
        for index, flip in zip(self.indices[batch], self.flips[batch]):
            image, labels = self.dataset.get_pair(int(index))
            if flip:
                image, labels = hflip_pair(image, labels)
            x = self.featurize(image)
            if x.ndim != 3 or x.shape[:2] != labels.shape:
                raise ValueError(
                    f"featurize must return (H, W, C) matching the mask {labels.shape}, "
                    f"got {x.shape}."
                )
            y, w = segmentation_targets(
                labels, self.target_class_ids, self.ignore_index
            )
            xs.append(x)
            ys.append(y)
            ws.append(w)
        return np.stack(xs), np.stack(ys), np.stack(ws)

    def on_epoch_end(self) -> None:
        self._shuffle()
