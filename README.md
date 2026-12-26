# mnist-from-scratch

A fully connected neural network written from scratch in pure Python — no NumPy, no PyTorch, no TensorFlow in the model — and trained to recognize handwritten digits from the MNIST dataset.

Every piece of the math is implemented by hand: matrices and vectors, the forward pass, activation functions and their derivatives, loss functions and their gradients, backpropagation, and gradient descent. TensorFlow is used for one thing only: downloading the MNIST images.

## What's implemented

| Component | Where |
|---|---|
| `Matrix` and `Vector` classes: matrix × vector, transpose, Hadamard product, subtraction, norm | `mnist_from_scratch/linalg.py` |
| Activations with derivatives: Sigmoid (overflow-clipped), Tanh, ReLU | `mnist_from_scratch/activations.py` |
| Losses with last-layer gradients: Mean Squared Error, Binary Cross-Entropy (with the Sigmoid + BCE simplification δ = a − y) | `mnist_from_scratch/losses.py` |
| Neurons, layers, and weight matrices connecting layers; the forward pass | `mnist_from_scratch/layers.py` |
| `NeuralNetwork`: configurable layer sizes and per-layer activations, backpropagation, stochastic gradient descent | `mnist_from_scratch/network.py` |

Backpropagation computes each layer's error from the layer after it:

```
δ_L = ∂C/∂a ⊙ f'(z_L)                (output layer; a − y for Sigmoid + BCE)
δ_l = (W_{l+1}ᵀ δ_{l+1}) ⊙ f'(z_l)   (hidden layers)
∂C/∂w = a_in · δ_out,   ∂C/∂b = δ
```

## The MNIST model

```
784 inputs (28×28 pixels, scaled to 0–1)
 → 128 neurons, tanh
 → 64 neurons, tanh
 → 10 outputs, sigmoid (one per digit)
```

- Loss: binary cross-entropy across the 10 one-hot outputs
- Optimizer: stochastic gradient descent, one update per image, learning rate 0.05
- Training data: the first 5,000 of MNIST's 60,000 training images, one pass
- Weights initialized uniformly in [−1, 1], biases in [−0.01, 0.01]

After training, the script prints the first 100 images from MNIST's separate 10,000-image test set as ASCII art in the console, along with the network's 10 output values for each.

## Project structure

```
mnist_from_scratch/   the neural network library
examples/
  mnist.py            handwritten digit recognition on MNIST
  logic_gates.py      a tiny 2-4-2 network learning two logic functions, with a train/test split
tests/                unit tests (unittest)
```

## Running it

Requires Python 3 (developed with 3.13). The library itself has no dependencies; the MNIST example needs TensorFlow to download the dataset.

```bash
pip install -r requirements.txt

# from the repository root:
python -m examples.mnist         # train on MNIST and print test-set predictions
python -m examples.logic_gates   # small, fast example
python -m unittest               # run the tests
```

Because everything runs in pure Python with one object per neuron, MNIST training is slow (each image touches about 110,000 weights in the forward pass and again in the update). That is the trade-off for having every operation written out explicitly.

## Next steps

- Measure and report test-set accuracy (argmax of the outputs vs. the true labels)
- Softmax output with categorical cross-entropy
- Mini-batches, multiple epochs, and Xavier/He weight initialization
- A vectorized NumPy version to compare speed against this one
