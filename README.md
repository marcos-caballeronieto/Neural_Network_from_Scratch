# Neural Network from Scratch

This project is an educational implementation of neural networks built from scratch using Python and NumPy, alongside notebook experiments with Keras and PyTorch. The goal is to understand both the mathematical foundations of neural networks and how popular deep learning frameworks are used in practice.

## Project Overview

The project explores the core concepts of neural networks including:
- **Forward propagation**: Matrix multiplications, bias addition, and activation functions (ReLU, Sigmoid)
- **Loss functions**: Mean Squared Error (MSE) for measuring prediction error
- **Backpropagation**: Computing gradients using the chain rule to update weights and biases
- **Gradient descent**: Iteratively optimizing the network parameters to minimize loss

## Project Structure

### `basic_approach.py` — First Approach (Not Functional)

This file represents the **initial experimental implementation** where I translate the mathematical theory of neural networks into code. It serves as a "building ground" to develop intuition and verify the mathematical derivations before creating a proper class-based implementation.

**Key characteristics:**
- Implements a 3-layer network (input → hidden → hidden → output) with hardcoded dimensions
- Uses manual loops for activation functions and their derivatives (later to be vectorized)
- Contains forward pass, loss calculation (MSE), and a partial backpropagation implementation
- Includes a simple benchmark test with one-hot encoded vectors (0-9)
- **Important**: This file is **not functional** as a complete neural network. It is a work-in-progress learning exercise with incomplete backpropagation logic and several known issues that need to be resolved.

**Purpose:** Validating mathematical understanding, experimenting with matrix dimensions, and deriving backpropagation gradients step by step before refactoring into a clean, reusable class structure.


### `neural_network_class.py` — Class-Based Implementation

The class-based neural network implementation is complete. It accepts a list of layer dimensions, so the input layer, any number of hidden layers, and the output layer can be configured without changing the network logic.

Implemented functionality:
- Xavier/He-style random weight initialization and zero-initialized biases
- ReLU activations for hidden layers and sigmoid activation for the output layer
- Forward propagation with cached intermediate values
- Mean Squared Error loss calculation
- Backpropagation with gradient-descent updates
- Sample-by-sample training through configurable epochs and learning rate
- A simple one-hot encoded benchmark for learning the numbers 0 through 9

### `cross_entropy_NN.py` — Cross-Entropy Neural Network

This implementation extends the class-based network for multiclass classification by replacing the sigmoid output and Mean Squared Error loss with a softmax output and categorical cross-entropy loss.

Implemented functionality:
- ReLU activations in the hidden layers
- Numerically stabilized softmax activation in the output layer
- Categorical cross-entropy loss with clipped predictions
- Simplified softmax and cross-entropy gradient for backpropagation
- One-hot prediction transformation based on the most likely class
- Accuracy calculation for comparing predicted and real labels
- A one-hot encoded benchmark using a lower learning rate

### `batch_NN.py` — Batched Cross-Entropy Neural Network

The batched implementation adapts the cross-entropy network for training on multiple
samples at once instead of updating the weights after every individual image.

Implemented functionality:
- Configurable mini-batch training
- Vectorized forward propagation for a batch of inputs
- Average gradients calculated across each batch
- Gradient clipping to keep weight and bias updates stable
- Numerically stabilized softmax and categorical cross-entropy
- Validation accuracy reported after every epoch
- Prediction and accuracy helpers for one-hot or integer labels

The implementation also includes a small 0-9 benchmark and can be run directly with
`python batch_NN.py`.

### `digit_recognition.ipynb` — Digit Recognition

This notebook applies the from-scratch networks to the provided MNIST-style image
dataset. It loads the training and test arrays, splits the training data into a 90%
training set and 10% validation set, flattens each 28x28 image into 784 inputs, and
normalizes pixel values to the range 0-1.

The digit labels are converted to 10-element one-hot vectors. The network
architecture uses 784 input neurons, hidden layers such as `30, 40, 20`, and 10
output neurons for digits 0 through 9. Both the sample-by-sample and mini-batch
cross-entropy implementations are used for experimentation.

### `keras_pytorch_usage.ipynb` — Keras and PyTorch Implementations

This notebook is a practical introduction to using Keras and PyTorch for digit
classification with the provided MNIST-style dataset. It normalizes image pixels,
creates a 90%/10% training and validation split, and prepares labels for training.
The notebook implements and trains three models:

- **Keras dense network** — A feed-forward model with 30- and 20-unit ReLU hidden
  layers and a 10-class softmax output. It uses Adam and categorical cross-entropy,
  and saves the trained model as `my_model.keras`. Keras is configured to use its
  PyTorch backend in this notebook.
- **PyTorch dense network** — A native PyTorch feed-forward model with 30- and
  20-unit ReLU hidden layers and 10 output logits. It uses cross-entropy loss and
  stochastic gradient descent, and saves its weights to `model.pth`.
- **PyTorch CNN** — A convolutional model that keeps images in 28x28 form, uses two
  convolution and max-pooling stages, then classifies with a fully connected layer.
  It uses Adam and cross-entropy loss, evaluates on the validation and test sets, and
  saves its weights to `cnn_model.pth`.

The notebook provides hands-on practice with both framework APIs, including model
definition, training, evaluation, prediction, and saving/loading models.
