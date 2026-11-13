import numpy as np

# Missing ingestion, epochs and other functionalities for later, just the basic logic
# Does not work by itself, it is just a building groundd to create a class

###---------- Basic Structure Initialization
# n_input_neurons = 784 # For the 28x28 handwritten digits dataset
n_input_neurons = 10 # For the one-hot encoded numbers 0-9
n_hidden_layer_1 = 15
n_hidden_layer_2 = 15
n_output = 10 # For the 10 possible digits

# Layer Arrays 
input_layer = np.random.rand(1, n_input_neurons) # Just random data for now
hidden_layer_1 = np.empty((1, n_hidden_layer_1))
hidden_layer_2 = np.empty((1, n_hidden_layer_2))
output_layer = np.empty((1, n_output)) 
# Weigths Matrices
input_matrix = np.random.randn(n_input_neurons, n_hidden_layer_1)
hidden_matrix = np.random.randn(n_hidden_layer_1, n_hidden_layer_2)
output_matrix = np.random.randn(n_hidden_layer_2, n_output)
# Bias arrays
layer_1_bias = np.random.randn(1,15)
layer_2_bias = np.random.randn(1,15)
output_bias = np.random.randn(1,10)

# Activation function (ReLU)
def relu_activation(array):
    i = 0
    new_array = np.empty(array.shape)
    while i < array.size:
        if array[i] < 0:
            new_array[i] = 0
        else:
            new_array[i] = array[i]
        i += 1
    return new_array
    # Change to Matrix-Vector Logic later

# Activation function (Percentages for the output)
def sigmoid(array):
    i = 0
    new_array = np.empty(array.shape)
    while i < array.size:
        x = array[i]
        sigmoid = 1/(1 +np.exp(-x))
        new_array[i] = sigmoid
        i += 1
    return new_array
    # Change to Matrix-Vector Logic later


###---------- Forward feed logic
# Step 1: Input values multiplied by input matrix
product1 = np.matmul(input_layer, input_matrix)
z1 = np.add(product1, layer_1_bias)
hidden_layer_1[0] = relu_activation(z1[0])

# Step 2: Hidden layer 1 values by hidden matrix
product2 = np.matmul(hidden_layer_1, hidden_matrix) 
z2 = np.add(product2, layer_2_bias)
hidden_layer_2[0] = relu_activation(z2[0])

# Step 3: Hidden layer 2 values by output matrix
product3 = np.matmul(hidden_layer_2, output_matrix) 
z3 = np.add(product3, output_bias)
output_values = np.empty(output_layer.shape)
output_values[0] = sigmoid(z3[0])

###---------- Loss function
real_labels = np.ones((1,10)) # Just as a place holder for now, will be replaced by the actual labels later
mean_squared_error = np.square(real_labels - output_values)
total_mse = np.sum(mean_squared_error) / mean_squared_error.size # This is the function we want to minimize


###---------- Backpropagation logic V1
# When creating the functional version I realised this version did not make sense for the rest of layers other than the last one
learning_rate = 1
epochs = 20 # multiple epoch will be adapted later
#weigth_change = learning_rate * output_unit_error # Output unit error is the gradient of the error with respect to each parameter 
# Forward feed was: Neuron values are multiplied by weights, bias is summed and activation function used 
# We want to derive the cost function respective to the neuron values

# The first step is to find the derivative of the cost function
# The derivative has a factor 2/n (total_mse is divided by n, and the 2 comes from the square)
# The derivate conserves the (X-Y) factor where X is the target value and Y the predictions
# Using the chain rule we also get the Y' term
# this yields the derivative dL/dY = 2/n(X-Y)Y'
# mse_derivative = 2/mean_squared_error.size * (X - Y) * Y_derivative 
# Where Y_derivative is equal to sigmoid derivative and a negative sing

# First partial derivative is with respect to the activation function (Sigmoid function for the output, ReLU for the rest)
z3_cache = z3 # We want to cache the z3 value to make the calculations on the previus z3 value while updating the actual value
def sigmoid_derivative(z):
    # Sigmoid: f(x) = 1/1+exp(-x) , f'(x) = f(x)(1-f(x))
    # In this case f(x) = f(z3) ,
    # f'(z3) = f(z3)(1-f(z3))
    result = sigmoid(z[0])*(np.ones((1,10))-sigmoid(z[0]))
    return result
    # Change to Matrix-Vector Logic later

def relu_derivative(z):
    # ReLu. f(x) = 0 if x < 0 and x if x > 0
    # f'(x) = 0 if x < 0 and 1 if x > 0
    result = []
    for i in range(len(z[0])):
        if z[0][i] <= 0: # Do not know if it should be <= or <
            result.append(0) 
        else:
            result.append(1) 
    return result
    # Change to Matrix-Vector Logic later

Y_derivative = - sigmoid_derivative(z3_cache)
mse_derivative = 2/mean_squared_error.size * (real_labels - output_values) * Y_derivative
# z3 was just the sum of the matrix multiplication + the bias, the second partial derivative is with respect to the bias
# The derivative of z3 with respect to a specific weigth is the z2 value multipliying it
# The final derivative is the multiplication of the mse_derivative, by the Y derivative (alredy done) and by z2
value2_cache = hidden_layer_2
final_derivative = np.matmul(np.transpose(hidden_layer_2), mse_derivative)
old_weigths = output_matrix
new_weigths = old_weigths - (learning_rate * final_derivative)

###---------- Backpropagation logic V2

def backpropagation(self, real_labels):
        for n in range(self.nlayers - 2, -1, -1):
            if n == (self.nlayers -2):
                Y_derivative = sigmoid_derivative(self.z_cache_arrays[-1])
                mse_derivative = - 2/self.layer_arrays[-1].size * (real_labels - self.layer_arrays[-1]) * Y_derivative
                final_derivative_w = np.matmul(np.transpose(self.layer_arrays[n]), mse_derivative)
                # For the bias the derivative of z with respect to b is just 1 so it is mse_derivative in this case
                final_derivative_b = mse_derivative
                # We use the previus derivative until the point before derivating respect to the weigth (mse_derivative)
                previous_derivative = mse_derivative
            else:
                # The weigths in the last layer only affect the connection between one output and one hidden neuron from the previus layer
                # Meanwhile the weigths in the hidden layer have an effect on more than one neuron in the second next layer
                # When it comes to the derivative this means that derviatives from hidden layers before the last one are composed by the previous 
                # Multiplied by the derviative of the previous layer with respesct to the new weigths
                # When it comes to the shapes the final derivative has the same shape as its corresponding weigths
                # final_derivative = previous_derivative * new_derivative_1 + previous_derivative * new_derivative_2
                # The new derivative is the previous derivative dL/dz(n+1) multiplied by dz(n+1)/da(n) * da(n)/dz(n) * dz(n)/dw(n)
                # dz(n+1)/da(n) = w(n+1)
                # da(n)/dz(n) = relu derivative
                # dz(n)/dw(n) = a(n-1)
                previous_derivative = np.matmul(previous_derivative, np.transpose(self.weigth_matrices[n + 1])) # (1x10) * (15X10)T = (1x15)
                dadz = previous_derivative * relu_derivative(self.z_cache_arrays[n])
                final_derivative_w = np.matmul(np.transpose(self.layer_arrays[n]), dadz) # (1x15)T * (1x15) = (15x15) 
                final_derivative_b = dadz
                previous_derivative = dadz
            old_weigths = self.weigth_matrices[n]
            self.weigth_matrices[n] = old_weigths - (self.learning_rate * final_derivative_w)
            old_bias = self.bias_arrays[n]
            self.bias_arrays[n] = old_bias - (self.learning_rate * final_derivative_b)


###---------- First Simple Benchmark
# Just to see if the most basic approach works, I will try to make the model learn a list of numbers from 0 to 9, with the input being a one-hot encoded vector of length 10, and the output being the same vector.
# This can later be transformed into the famous MNIST dataset, but for now I will just use this simple approach to see if the model can learn the basic logic of a neural network.
def create_benchmark_vector(length):
    vector = np.random.randint(0,10,size=length)
    labels = np.zeros((length, 10))
    for i in range(length):
        for j in range(10):
            if vector[i] == j:
                labels[i][j] = 1
    return vector, labels

target_vector = create_benchmark_vector(20)