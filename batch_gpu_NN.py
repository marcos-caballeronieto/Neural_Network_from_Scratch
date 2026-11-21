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
        real_labels = np.asarray(real_labels)
        batch_size = real_labels.shape[0]

        for n in range(self.nlayers - 2, -1, -1):
            if n == self.nlayers - 2:
                dZ = self.layer_arrays[-1] - real_labels
                previous_derivative = dZ
            else:
                previous_derivative = np.matmul(previous_derivative,np.transpose(self.weigth_matrices[n + 1]))
                dZ = previous_derivative * relu_derivative(self.z_cache_arrays[n])
                previous_derivative = dZ

            final_derivative_w = np.matmul(np.transpose(self.layer_arrays[n]),dZ) / batch_size
            final_derivative_b = np.sum(dZ,axis=0,keepdims=True) / batch_size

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

    def transform_predictions(self, pred_vector):
        output = np.zeros(pred_vector.shape)
        output[0,np.argmax(pred_vector, axis=None)] = 1
        return output

    def calculate_accuracy(self, y_pred, y_real):
        equal = np.equal(y_pred, y_real)
        correct_list = [1 if equal[i][0][0] == True else 0 for i in range(0,len(equal))]
        precision = np.sum(correct_list) / len(correct_list)
        return precision
