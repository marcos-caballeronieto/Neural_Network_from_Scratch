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

---

### Other Files (Work in Progress)

The following files exist but are not yet documented as they are still under active development:
- `neural_network_class.py` — Class-based refactor with dynamic layer configuration
- `second_approach.py` — Planned implementation using cross-entropy loss

*Documentation for these files will be added as they mature.*
