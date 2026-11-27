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
class BatchCrossEntropyNN:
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
        input_array = np.asarray(input_array)
        if input_array.shape[-1] != self.dimensions[0]:
            raise ValueError(
                f"Input width must be {self.dimensions[0]}, "
                f"but received {input_array.shape[-1]}"
            )

        batch_size = input_array.size // self.dimensions[0]
        self.layer_arrays[0] = input_array.reshape(batch_size, self.dimensions[0])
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
        real_labels = np.asarray(real_labels)
        batch_size = real_labels.shape[0]
        real_labels = real_labels.reshape(batch_size, -1)
        if real_labels.shape[1] != self.dimensions[-1]:
            raise ValueError(
                f"Label width must be {self.dimensions[-1]}, "
                f"but received {real_labels.shape[1]}"
            )
        old_weights = [weights.copy() for weights in self.weigth_matrices]

        for n in range(self.nlayers - 2, -1, -1):
            if n == self.nlayers - 2:
                dZ = (
                    self.layer_arrays[-1].reshape(batch_size, -1) - real_labels
                )
                previous_derivative = dZ
            else:
                previous_derivative = np.matmul(previous_derivative, np.transpose(old_weights[n + 1]))
                dZ = previous_derivative * relu_derivative(
                    self.z_cache_arrays[n].reshape(batch_size, -1)
                )
                previous_derivative = dZ

            current_activation = self.layer_arrays[n].reshape(batch_size, -1)
            final_derivative_w = np.matmul(np.transpose(current_activation), dZ) / batch_size
            final_derivative_b = np.sum(dZ, axis=0, keepdims=True) / batch_size

            weight_gradient_norm = np.linalg.norm(final_derivative_w)
            if weight_gradient_norm > 5.0:
                final_derivative_w *= 5.0 / weight_gradient_norm

            bias_gradient_norm = np.linalg.norm(final_derivative_b)
            if bias_gradient_norm > 5.0:
                final_derivative_b *= 5.0 / bias_gradient_norm

            self.weigth_matrices[n] -= (self.learning_rate * final_derivative_w)
            self.bias_arrays[n] -= (self.learning_rate * final_derivative_b)

    def train(self, input_data, labels_data, val_data, val_labels, batch_size=64):
        input_data = np.asarray(input_data)
        labels_data = np.asarray(labels_data)
        val_data = np.asarray(val_data)
        val_labels = np.asarray(val_labels)

        for epoch in range(self.epochs):
            indices = np.random.permutation(len(input_data))

            for start in range(0, len(input_data), batch_size):
                batch_indices = indices[start:start + batch_size]

                batch_inputs = input_data[batch_indices]
                batch_labels = labels_data[batch_indices]

                self.feed_forward(batch_inputs)
                self.backpropagation(batch_labels)

            y_pred = self.predict(val_data)
            acc = self.calculate_accuracy(y_pred, val_labels)

            print(f"Epoch: {epoch + 1} accuracy: {acc:.4f}")

    def predict(self, input_data):
        results = []
        for n in range(0, len(input_data)):
            self.feed_forward(input_data[n])
            result = self.transform_predictions(self.layer_arrays[-1])
            results.append(result)
        return results 

    def transform_to_digit(self, labels):
            labels = np.asarray(labels)
            if labels.ndim > 1 and labels.shape[-1] > 1:
                return np.argmax(labels, axis=-1).reshape(-1)
            else:
                return labels.reshape(-1)

    def transform_predictions(self, pred_vector):
        output = np.zeros(pred_vector.shape)
        output[0,np.argmax(pred_vector, axis=None)] = 1
        return output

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


def create_benchmark_vector(length):
    values = np.random.randint(0, 10, size=length)
    inputs = np.zeros((length, 1, 10), dtype=np.float64)
    labels = np.zeros((length, 1, 10), dtype=np.float64)

    inputs[np.arange(length), 0, values] = 1
    labels[np.arange(length), 0, values] = 1

    return inputs, labels


def run_mini_benchmark():
    np.random.seed(42)

    train_inputs, train_labels = create_benchmark_vector(100)
    nn = BatchCrossEntropyNN([10, 20, 30, 10], epochs=20, learning_rate=0.2)
    nn.train(
        train_inputs,
        train_labels,
        val_data=train_inputs,
        val_labels=train_labels,
        batch_size=16
    )

    predictions = nn.predict(train_inputs)
    accuracy = nn.calculate_accuracy(predictions, train_labels)
    print(f"Mini benchmark accuracy: {accuracy:.4f}")


if __name__ == "__main__":
    run_mini_benchmark()
