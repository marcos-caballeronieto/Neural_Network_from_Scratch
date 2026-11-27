# Use cross entropy and softmax instead of MSE and sigmoid since it avoids vanishing gradient and produces faster learning

import numpy as np

### Activations Functions
    
def relu_activation(array):
    new_array = array * (array > 0)
    return new_array

def sigmoid_activation(array):
    new_array = 1/(1 +np.exp(-array))
    return new_array

def softmax_activation(array):
    shifted = array - np.max(array, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)

### Activation Functions Derivatives

def relu_derivative(array):
    derivative = array > 0
    return derivative

def sigmoid_derivative(array):
    derivative = sigmoid_activation(array) * (np.ones(array.shape) - sigmoid_activation(array))
    return derivative

# For the softmax derivative paired with cross entropy loss the derivative is just the loss




### Neural Network Class
class CrossEntropyNeuralNetwork:
    # Must provide dimensions in a list where the first element is the number of input layer neurons
    # The last one the number of output layer neurons
    # And the rest in the middle, as much as desired, are the number of neurons for each hidden layer
    def __init__(self, dimensions: list, epochs: int, learning_rate: float):
        self.nlayers = len(dimensions)
        self.dimensions = [dimensions[n] for n in range(self.nlayers)]
        self.epochs = epochs    
        self.learning_rate = learning_rate        
        # Layer arrays list
        self.layer_arrays = [np.empty((1, dimensions[n])) for n in range(self.nlayers)] 
        # Weigth Matrices list # Scale weights by sqrt(2 / fan_in) so ReLU activations stay active and well-scaled
        self.weigth_matrices = [np.random.randn(dimensions[n], dimensions[n + 1]) * np.sqrt(2.0 / dimensions[n]) for n in range(self.nlayers - 1)]
        # Bias Arrays list # Start biases at zero to prevent initial dead ReLUs
        self.bias_arrays = [np.zeros((1, dimensions[n])) for n in range(1, self.nlayers)]
        # Cache arrays 
        self.z_cache_arrays = [np.empty((1, dimensions[n])) for n in range(1,self.nlayers)]

    def feed_forward(self, input_array):
        self.layer_arrays[0] = input_array
        for n in range(self.nlayers - 1):
            product = np.matmul(self.layer_arrays[n], self.weigth_matrices[n])
            z = np.add(product, self.bias_arrays[n])
            self.z_cache_arrays[n] = z
            if n != (self.nlayers - 2):
                a = relu_activation(z)
            else:
                a = softmax_activation(z)
            self.layer_arrays[n+1] = a
        

    def calculate_loss_function(self, real_labels):
        mean_squared_error = np.square(real_labels - self.layer_arrays[-1])
        total_mse = np.mean(mean_squared_error)
        return total_mse

    def cross_entropy_loss(self, real_labels):
        eps = 1e-15
        preds = np.clip(self.layer_arrays[-1], eps, 1 - eps)
        real_labels = np.reshape(real_labels, preds.shape)
        return -np.sum(real_labels * np.log(preds))


    def backpropagation(self, real_labels):
        old_weights = [weights.copy() for weights in self.weigth_matrices]

        for n in range(self.nlayers - 2, -1, -1):
            if n == (self.nlayers -2):
                dZ = self.layer_arrays[-1] - real_labels
                final_derivative_w = np.matmul(np.transpose(self.layer_arrays[n]), dZ)
                final_derivative_b = dZ
                previous_derivative = dZ
            else:
                previous_derivative = np.matmul(previous_derivative, np.transpose(old_weights[n + 1]))
                dadz = previous_derivative * relu_derivative(self.z_cache_arrays[n])
                final_derivative_w = np.matmul(np.transpose(self.layer_arrays[n]), dadz) 
                final_derivative_b = dadz
                previous_derivative = dadz

            weight_gradient_norm = np.linalg.norm(final_derivative_w)
            if weight_gradient_norm > 5.0:
                final_derivative_w *= 5.0 / weight_gradient_norm

            bias_gradient_norm = np.linalg.norm(final_derivative_b)
            if bias_gradient_norm > 5.0:
                final_derivative_b *= 5.0 / bias_gradient_norm

            old_weigths = self.weigth_matrices[n]
            self.weigth_matrices[n] = old_weigths - (self.learning_rate * final_derivative_w)
            old_bias = self.bias_arrays[n]
            self.bias_arrays[n] = old_bias - (self.learning_rate * final_derivative_b)

    def train(self, input_data, labels_data, val_data, val_labels):
        # Training data must be a list with the input and target values arrays respectively
        # The lists must have the same size
        for epoch in range(0,self.epochs):
            for n in range(0, len(input_data)):
                self.feed_forward(input_data[n])
                self.backpropagation(labels_data[n])
            y_pred = self.predict(val_data)
            acc = self.calculate_accuracy(y_pred, val_labels)
            print("Epoch:" + str(epoch) + " accuracy:" + str(acc))

    def predict(self, input_data):
        results = []
        for n in range(0, len(input_data)):
            self.feed_forward(input_data[n])
            result = self.transform_predictions(self.layer_arrays[-1])
            results.append(result)
        return results 

    def transform_predictions(self, pred_vector):
        output = np.zeros(pred_vector.shape)
        output[0,np.argmax(pred_vector, axis=None)] = 1
        return output

    def transform_to_digit(self, labels):
        labels = np.asarray(labels)
        if labels.ndim > 1 and labels.shape[-1] > 1:
            return np.argmax(labels, axis=-1).reshape(-1)
        else:
            return labels.reshape(-1)

    def calculate_accuracy(self, y_pred, y_real):
        y_pred = np.asarray(y_pred)
        y_real = np.asarray(y_real)

        if y_pred.ndim > 1 and y_pred.shape[-1] > 1:
            y_pred = np.argmax(y_pred.reshape(-1, y_pred.shape[-1]), axis=1)
        else:
            y_pred = y_pred.reshape(-1)

        if y_real.ndim > 1 and y_real.shape[-1] > 1:
            y_real = np.argmax(y_real.reshape(-1, y_real.shape[-1]), axis=1)
        else:
            y_real = y_real.reshape(-1)

        return np.mean(y_pred == y_real)

    def save_parameters(self, path):
            arrays = {"dimensions": np.asarray(self.dimensions)}
            arrays.update({
                f"weight_{i}": weights
                for i, weights in enumerate(self.weigth_matrices)
            })
            arrays.update({
                f"bias_{i}": bias
                for i, bias in enumerate(self.bias_arrays)
            })
            np.savez_compressed(path, **arrays)
    
    def load_parameters(self, path):
        with np.load(path, allow_pickle=False) as saved:
            dimensions = saved["dimensions"].tolist()
            if dimensions != self.dimensions:
                raise ValueError(
                    f"Saved network dimensions {dimensions} don't match {self.dimensions}"
                )

            self.weigth_matrices = [
                saved[f"weight_{i}"].copy()
                for i in range(len(self.weigth_matrices))
            ]
            self.bias_arrays = [
                saved[f"bias_{i}"].copy()
                for i in range(len(self.bias_arrays))
            ]






    
        

nn1 = CrossEntropyNeuralNetwork([10,20,30,10],100,0.01)

###---------- First Simple Benchmark
# Just to see if the most basic approach works, I will try to make the model learn a list of numbers from 0 to 9, with the input being a one-hot encoded vector of length 10, and the output being the same vector.
# This can later be transformed into the famous MNIST dataset, but for now I will just use this simple approach to see if the model can learn the basic logic of a neural network.
def create_benchmark_vector(length):
    vector = np.random.randint(0,10,size=(length,1))
    labels = []
    for i in range(length):
            one_hot_vector = np.zeros((1,10))
            one_hot_vector[0,(vector[i,0])] = 1
            labels.append(one_hot_vector)
    return vector, labels

target_vector, labels = create_benchmark_vector(100)