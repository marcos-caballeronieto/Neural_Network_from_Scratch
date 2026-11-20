# Neural Network from Scratch

This project is an educational implementation of a neural network built entirely from scratch using Python and NumPy. The goal is to deeply understand the mathematical foundations and inner workings of neural networks by implementing every component manually—without relying on high-level deep learning frameworks like TensorFlow or PyTorch.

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

### Next: MNIST Ingestion, Training, and Evaluation

The next stage is to use the provided MNIST dataset to train and evaluate the neural network on handwritten digit classification.

Planned work:
- Implement ingestion and preprocessing for the MNIST image and label files
- Train the class-based network using the MNIST training set
- Evaluate predictions on the MNIST test set
- Add precision and other useful classification metrics
- Report training and evaluation results clearly
