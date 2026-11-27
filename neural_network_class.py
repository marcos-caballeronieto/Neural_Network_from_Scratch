import numpy as np

### Activations Functions
    
def relu_activation(array):
    new_array = array * (array > 0)
    return new_array

def sigmoid_activation(array):
    new_array = 1/(1 +np.exp(-array))
    return new_array

### Activation Functions Derivatives

def relu_derivative(array):
    derivative = array > 0
    return derivative

def sigmoid_derivative(array):
    derivative = sigmoid_activation(array) * (np.ones(array.shape) - sigmoid_activation(array))
    return derivative



### Neural Network Class
class FirstNeuralNetwork:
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
                a = sigmoid_activation(z)
            self.layer_arrays[n+1] = a
        

    def calculate_loss_function(self, real_labels):
        mean_squared_error = np.square(real_labels - self.layer_arrays[-1])
        total_mse = np.sum(mean_squared_error) / mean_squared_error.size
        return total_mse


    def backpropagation(self, real_labels):
        for n in range(self.nlayers - 2, -1, -1):
            if n == (self.nlayers -2):
                Y_derivative = sigmoid_derivative(self.z_cache_arrays[-1])
                mse_derivative = - 2/self.layer_arrays[-1].size * (real_labels - self.layer_arrays[-1]) * Y_derivative
                final_derivative_w = np.matmul(np.transpose(self.layer_arrays[n]), mse_derivative)
                final_derivative_b = mse_derivative
                previous_derivative = mse_derivative
            else:
                previous_derivative = np.matmul(previous_derivative, np.transpose(self.weigth_matrices[n + 1]))
                dadz = previous_derivative * relu_derivative(self.z_cache_arrays[n])
                final_derivative_w = np.matmul(np.transpose(self.layer_arrays[n]), dadz) 
                final_derivative_b = dadz
                previous_derivative = dadz
            old_weigths = self.weigth_matrices[n]
            self.weigth_matrices[n] = old_weigths - (self.learning_rate * final_derivative_w)
            old_bias = self.bias_arrays[n]
            self.bias_arrays[n] = old_bias - (self.learning_rate * final_derivative_b)

    def train(self, input_data, labels_data):
        # Training data must be a list with the input and target values arrays respectively
        # The lists must have the same size
        for epoch in range(0,self.epochs):
            for n in range(0, len(input_data)):
                self.feed_forward(input_data[n])
                self.backpropagation(labels_data[n])

    def predict(self, input_data):
        for n in range(0, len(input_data)):
            self.feed_forward(input_data[n])
            results = self.transform_predictions(self.layer_arrays[-1])
            return results 

    def transform_predictions(self, pred_vector):
        output = np.zeros(pred_vector.shape)
        output[0,np.argmax(pred_vector, axis=None)] = 1
        return output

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






    
        

nn1 = FirstNeuralNetwork([10,20,30,10],100,0.2)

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
nn1.train(labels, labels)
nn1.predict(labels)