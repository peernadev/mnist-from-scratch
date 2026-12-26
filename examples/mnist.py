import random
from mnist_from_scratch.network import NeuralNetwork
from mnist_from_scratch.activations import *
from mnist_from_scratch.losses import *
import math

# my_network = NeuralNetwork([1, 3, 3, 3, 3, 1], Sigmoid())
# my_network.set_layer_non_linearization(1, Tanh())
# my_network.set_layer_non_linearization(2, Tanh())
# my_network.set_layer_non_linearization(3, Tanh())
# my_network.set_layer_non_linearization(4, Tanh())
# my_network.set_loss_func(BinaryCrossEntropyError())
# training_data = []
#
# # generate 200 points
# for _ in range(10000):
#     x = random.uniform(-10, 10)
#     y = 1 if x >= 0 else 0
#     training_data.append(([x], [y]))
#
# # shuffle to avoid ordering effects
# random.shuffle(training_data)
# my_network.train(training_data)
#
# is_pos_probablities = []
# is_neg_probablities = []
#
# N = 100000
# for _ in range(N):
#     x = random.uniform(-10, 10)
#     is_positive = 1 if x >= 0 else 0
#     prediction = my_network.predict([x])
#
#     if is_positive:
#         is_pos_probablities.append(prediction[0])
#     else:
#         is_neg_probablities.append(prediction[0])
#
# print("------------------------------------------------------------------------------------------------------------------------")
# print(f"out of {N} trials")
# print(f"predicted positive with probability: {sum(is_pos_probablities)/len(is_pos_probablities)} when was actually positive")
# print(f"predicted positive with probability: {sum(is_neg_probablities)/len(is_neg_probablities)} when was not positive (negative)")
# print("------------------------------------------------------------------------------------------------------------------------")

# prediction = my_network.predict([5])
# print(prediction)
#
#
#
# more_complex_network = NeuralNetwork([2, 32, 32, 1], Sigmoid())
# more_complex_network.set_layer_non_linearization(1, ReLU())
# more_complex_network.set_layer_non_linearization(2, ReLU())
# more_complex_network.set_loss_func(BinaryCrossEntropyError())
#
# def generate_circle_data(
#     n_inside=8000,
#     n_boundary=4000,
#     n_outside=8000,
#     radius=10,
#     max_coord=20
# ):
#     data = []
#
#     def norm(x, y):
#         return [x / max_coord, y / max_coord]
#
#     # Inside — UNIFORM AREA
#     for _ in range(n_inside):
#         r = radius * math.sqrt(random.uniform(0, 1))
#         theta = random.uniform(0, 2*math.pi)
#         x = r * math.cos(theta)
#         y = r * math.sin(theta)
#         data.append((norm(x, y), [1]))
#
#     # Boundary
#     for _ in range(n_boundary):
#         r = random.uniform(radius - 0.5, radius + 0.5)
#         theta = random.uniform(0, 2*math.pi)
#         x = r * math.cos(theta)
#         y = r * math.sin(theta)
#         label = 1 if r <= radius else 0
#         data.append((norm(x, y), [label]))
#
#     # Outside
#     for _ in range(n_outside):
#         r = random.uniform(radius + 0.5, max_coord)
#         theta = random.uniform(0, 2*math.pi)
#         x = r * math.cos(theta)
#         y = r * math.sin(theta)
#         data.append((norm(x, y), [0]))
#
#     random.shuffle(data)
#     return data
#
# training_data = generate_circle_data()
# random.shuffle(training_data)
# more_complex_network.train(training_data)
#
# test_points = [
#     ([0, 0], 1),
#     ([5, 5], 1),
#     ([10, 0], 1),
#     ([7.07, 7.07], 1),
#     ([11, 0], 0),
#     ([10, 10], 0),
# ]
#
# for pt, label in test_points:
#     x, y = pt
#     prob = more_complex_network.predict([x/20, y/20])[0]
#     print(pt, label, f"{prob:.3f}")

# Define a function to print the image to the console using characters
def print_mnist_image_in_console(img_array, label):
    print(f"--- Image (Label: {label}) ---")
    for row in img_array:
        for pixel in row:
            # Use different characters based on pixel intensity
            if pixel == 0:
                print("  ", end="")
            elif pixel < 0.5:
                print(" . ", end="")
            else:
                print(" # ", end="")
        print() # Newline at the end of each row
    print("-------------------------")

import tensorflow as tf

network = NeuralNetwork([784, 128, 64, 10], Sigmoid())
network.set_layer_non_linearization(1, Tanh())
network.set_layer_non_linearization(2, Tanh())
network.set_loss_func(BinaryCrossEntropyError())

# Load the MNIST dataset. It returns two tuples for training and testing.
(train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.mnist.load_data()

# Normalize the images to a range of 0 to 1 (optional, but highly recommended for neural networks)

train_images_norm = train_images / 255.0
test_images_norm = test_images / 255.0

training_labels = []
training_images = []
for label, image in zip(train_labels, train_images_norm):
    lst = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    lst[label] = 1
    training_labels.append(lst)

    flat_list = []
    for sublist in image:
        flat_list.extend(sublist)
    training_images.append(flat_list)

    # print_mnist_image_in_console(image, lst)

testing_labels = []
testing_images = []
for label, image in zip(test_labels, test_images_norm):
    lst = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    lst[label] = 1
    testing_labels.append(lst)

    flat_list = []
    for sublist in image:
        flat_list.extend(sublist)
    testing_images.append(flat_list)

    # print_mnist_image_in_console(image, lst)


train_data = list(zip(training_images[0:5000], training_labels[0:5000]))
test_data = list(zip(testing_images, testing_labels))

network.train(train_data)

prediction_times = 100
for idx in range(prediction_times):

    minst_image = test_images_norm[idx]
    flat_image = test_data[idx][0]
    prediction = network.predict(flat_image)

    print_mnist_image_in_console(minst_image, prediction)

# The data is ready for training your model


