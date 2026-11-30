# Ensemble of CNNs on Fashion-MNIST

Trains a bootstrap-aggregated (bagged) ensemble of 5 small CNNs on Fashion-MNIST and compares it to a single CNN trained on the same data.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python ensemble_cnn.py
```

Outputs are printed and saved to `results/results.json` and `results/results.md`.
Options: `--n-records 50 --n-models 5 --epochs 3 --seed 42`.

## Data preprocessing

1. Load with `keras.datasets.fashion_mnist.load_data()`.
2. Keep only the **first 50** training and **first 50** test records.
3. Normalize pixels to `[0, 1]` (divide by 255).
4. Reshape to `(28, 28, 1)`.
5. Split the 50 training records with `train_test_split` (80/20, `random_state=42`) into **40 train / 10 validation**. The 50 test records are untouched.

## Model architecture

| Layer | Details |
|---|---|
| Conv2D | 32 filters, 3x3, ReLU |
| MaxPooling2D | 2x2 |
| Flatten | |
| Dense | 10 units, softmax |

Compiled with Adam and sparse categorical crossentropy.

## Ensemble and single-model setup

- **Ensemble:** 5 models. Each gets a bootstrap sample (same size as the training set, drawn with replacement) and trains for 3 epochs. Predictions on validation and test sets are the **average of the 5 softmax probability vectors**, then argmax.
- **Single model:** one identical CNN trained for 3 epochs on the full (non-resampled) 40-sample training set.

## Results

Run with the default settings (`seed=42`, 40 train / 10 validation / 50 test samples):

| Model | Validation Accuracy | Test Accuracy |
|---|---|---|
| Ensemble (5 CNNs) | 0.2000 | 0.3000 |
| Single CNN | 0.2000 | 0.2800 |

Individual ensemble members scored roughly 0.10-0.20 on validation and 0.26-0.32 on test.

### Comparison

The ensemble matched the single CNN on validation accuracy (0.20 vs 0.20) and scored slightly higher on the test set (0.30 vs 0.28). The 0.02 test difference is one image out of 50, so it is not statistically meaningful.

- With only 40 training, 10 validation and 50 test samples, one image is worth 10% (validation) or 2% (test), so results are noisy and change with the random seed.
- 3 epochs on 40 images leaves every model heavily undertrained. All scores are only modestly above random chance (0.10).
- The ensemble's benefit here is mainly variance reduction: its test accuracy sits within the range of its individual members and slightly above the single model.
- Each bootstrap sample contains only about 63% unique images, so each member sees less data than the single model. This can offset the ensemble's gains on such a small set.
- With more data or more epochs, a larger gap between ensemble and single model would be expected.
