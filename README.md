# Generative Adversarial Networks

Two experiments in adversarial learning: one-dimensional Gaussian distribution modeling with Keras and handwritten digit generation with PyTorch.

## Experiments
- `gaussian_gan.ipynb`: distribution fitting and quantitative comparison.
- `mnist_gan.ipynb`: fully connected GAN, 100-dimensional noise and 100 training epochs.

The Gaussian experiment did not reliably recover the target distribution. MNIST samples can be visualized across training epochs; no formal generative quality benchmark was recorded.

## Run
Install `tensorflow`, `keras`, `torch`, `torchvision`, `numpy`, `scipy`, `matplotlib` and `jupyter`. Run the notebooks independently. MNIST downloads through torchvision.

Adapted from course-provided starter notebooks with attribution retained. Verify redistribution permission before reusing the starter material.
