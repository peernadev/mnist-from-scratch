import random

from mnist_from_scratch.network import NeuralNetwork
from mnist_from_scratch.activations import *
from mnist_from_scratch.losses import *

network = NeuralNetwork([2,4,2], Sigmoid())
network.set_layer_non_linearization(1, ReLU())

network.set_loss_func(BinaryCrossEntropyError())

inputs = [[0,0],[0,1],[1,0],[1,1]]
data = []
for _ in range(1000):
    x = random.choice(inputs)
    contains_one = int(1 in x)
    contains_zero = int(0 in x)
    data.append(([x[0], x[1]], [contains_one, contains_zero]))

training_data = data[0:len(data) // 2]
testing_data = data[len(data) // 2:]

network.train(training_data)

for test_point, expected_output in testing_data:
    prediction = network.predict(test_point)
    print("-----------------------------------------------------------------")
    print(f"Predicted output: {prediction}, Expected output: {expected_output}")
    normalized_prediction = [round(prediction[0]), round(prediction[1])]
    print(f"normalized output: {normalized_prediction}, Expected output:  {expected_output}")
    print("-----------------------------------------------------------------")


# print(network)