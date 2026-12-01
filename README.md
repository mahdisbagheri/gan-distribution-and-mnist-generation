# Generative Adversarial Networks: Distribution Learning and Image Generation

Two adversarial learning experiments exploring continuous distribution modeling and unconditional handwritten digit generation.

## Gaussian distribution learning

A fully connected Keras GAN maps 10-dimensional noise to scalar samples. Generator and discriminator each use a 64-unit hidden layer. Training uses binary cross-entropy, Adam, batch size 128, real-label smoothing (0.9), and 3,000 update steps on a pool of 12,800 Gaussian observations.

| Metric | Reference | Generated |
|---|---:|---:|
| Mean | -0.0088 | 3.2426 |
| Standard deviation | 0.9943 | 0.3763 |
| Wasserstein distance | — | 3.2514 |

The generator produces a shifted, under-dispersed distribution rather than accurately recovering the target Gaussian.

## MNIST digit generation

A PyTorch GAN trained on MNIST with alternating generator and discriminator updates.

- Generator: 100 → 32 → 64 → 128 → 784, with Tanh output.
- Discriminator: 784 → 128 → 64 → 32 → 1 logit.
- LeakyReLU, dropout, BCEWithLogitsLoss and Adam (LR 0.002).
- Batch size 64; 100 epochs; real images normalized to [-1, 1].

| Epoch | Discriminator loss | Generator loss |
|---|---:|---:|
| 1 | 1.1441 | 1.9365 |
| 10 | 1.1803 | 1.0413 |
| 50 | 1.1984 | 1.0284 |
| 100 | 1.1635 | 1.0910 |

Digit-like structures emerge over training, although artifacts remain. Fixed-noise visualizations track generation quality over time.

## Getting started

Install TensorFlow, Keras, PyTorch, torchvision, NumPy, SciPy, Matplotlib and Jupyter. Run [gaussian_gan.ipynb](gaussian_gan.ipynb) and [mnist_gan.ipynb](mnist_gan.ipynb) independently. MNIST downloads through torchvision.

## Limitations and attribution

Adversarial losses alone do not establish generative quality. No FID, diversity benchmark or repeated-seed analysis was recorded. Adapted from supplied academic starter notebooks; redistribution rights should be verified before reuse.

## Recorded results visualization

![Recorded experiment comparison](figures/recorded_results.svg)

## Dataset configuration and validation checks

Set `PROJECT_DATA_DIR` to the input directory (standard: `data/`). Run from the repository root.

```bash
pip install -r requirements.txt
python -m pytest -q
```

Tests check notebook syntax and selected model behavior; the full training runs are not part of the test suite.
