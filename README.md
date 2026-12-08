# Indoor Semantic Segmentation

This project explores semantic segmentation on the [NYU Depth Dataset V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html). We establish the simplest baselines and build on top of them in order to analyze the development of semantic segmentation methods.

## Setup

### Dataset

Download the labeled NYU Depth V2 file from the dataset page and place it on the following path:

```text
data/raw/nyu_depth_v2_labeled.mat
```

The loader expects the labeled MATLAB file with its images, labels, class names, and scene names. Dataset files are not tracked by Git. By default, data is read from `data/`. However, it is possible to set `DATA_DIR` before running the scripts to use a different data root. The expected subdirectory is `raw/`.

### Project

Python 3.10 or newer is required. From the repository root, install the package and its dependencies:

```bash
python -m pip install -e .
```

For notebook support, install the optional development dependencies:

```bash
python -m pip install -e ".[dev]"
```

> [!NOTE]
> The repository also includes a Conda environment specification in [`environment.yaml`](environment.yaml):
>
> ```bash
> conda env create -f environment.yml
> conda activate semseg
> ```

## Run the baselines

Generate the train, validation, and test splits:

```bash
python scripts/split.py
```

The splits are saved as JSON under `data/splits/`. Split settings come from `configs/dataset/nyu_depth_v2.yaml` and can be overridden, for example `python scripts/split.py dataset.split.random_state=1`.

Train an experiment by choosing a model and a feature set. Always pass an explicit `name`, because it names the run folder and the notebooks look runs up by it:

```bash
# Logistic regression on single-pixel RGB
python scripts/train.py model=logreg features=pixel name=logreg_rgb

# Logistic regression on RGB plus pixel position
python scripts/train.py model=logreg features=pixel features.with_position=true name=logreg_rgb_xy

# Random forest on raw 15x15 patches
python scripts/train.py model=rf features=patch name=rf_patch

# MLP on patch statistics
python scripts/train.py model=mlp features=patch_stats name=mlp_patch_stats
```

Any value can be overridden on the command line, for example `features.params.patch_size=31` or `sampling.samples_per_image=200`. Experiment notebooks can also launch these commands from a commented cell.

The decision threshold is not configured. After training, it is chosen to maximize F1 on the validation set and saved with the model.

## Configuration

Configs are composed with [Hydra](https://hydra.cc) from groups. Their schemas live in `src/semseg/config.py`.

- [`configs/config.yaml`](configs/config.yaml): root experiment config (seed, sampling, task, output flags, run directory)
- `configs/dataset/`: dataset specification, including split fractions and seed
- `configs/features/`: feature sets (`pixel`, `patch`, and variants with position or statistics)
- `configs/model/`: model hyperparameters (`logreg`, `rf`, `mlp`, ...)
- [`configs/split.yaml`](configs/split.yaml): config for `scripts/split.py`

To add a model, implement or import the estimator, register it in `MODELS` in `models.py`, and add one YAML file under `configs/model/`. A feature set works the same way, using `FEATURES` in `features.py`.

## Outputs

Each run is written to `outputs/<date>/<time>_<name>/`:

- `.hydra/config.yaml`: full composed config of the run
- `train.log`: log of the run
- `checkpoints/model.joblib`: the trained model and its tuned threshold
- `results/validation_metrics.json`: validation metrics
- `results/threshold.json`: the F1-optimal threshold
- `results/splits.json`: indices of the train/validation/test images
- `figures/`: plots saved by notebooks

Metrics include ROC AUC, average precision, accuracy, precision, recall, F1, intersection over union (IoU), and a confusion matrix. They are computed on randomly sampled pixels.

## Notebooks

Notebooks load finished runs, evaluate them on the test split, and plot results. Run names are looked up by the `name` given at training time, and the latest matching run is used.

- `01_eda.ipynb`: dataset exploration
- `02_pixel_baseline.ipynb`: logistic regression on RGB and RGB + position

## Feature kinds

Every feature is either a `pixel` feature (computed for sampled pixels, shape `(N, D)`) or an `image` feature (a dense `(H, W, C)` tensor). Every model declares which kind it takes (`input_kind`, default `pixel`), and `scripts/train.py` stops before loading data if the two do not match, or if `features.with_position` is set for a feature that is not flat.

## Data augmentation

Training data can be doubled with horizontal mirroring: `python scripts/train.py ... augmentation.hflip=true`. Only the training split is augmented, validation and test data are never flipped. For sampled-pixel models every training image contributes `samples_per_image` pixels from the original and the same number from its mirrored copy. For full-image models every image is served twice per epoch (so an epoch has twice as many steps).
