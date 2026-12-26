import random
import unittest
from neural_network_two.network_model.network import *

class TestNetwork(unittest.TestCase):
    def test_one_input_one_output_network(self):
        def non_linearization(x): return x
        network = NeuralNetwork([1, 1], non_linearization)
        network.set_neuron_bias(1,0,1)
        network.set_connection_weight(0,0,0,2)
        prediction_vector = network.predict([1])
        self.assertEqual(prediction_vector, [3])

    def test_two_input_one_output_network(self):
        def non_linearization(x): return x
        network = NeuralNetwork([2, 1], non_linearization)
        network.set_neuron_bias(1,0,1)
        network.set_connection_weight(0,0,0,2)
        network.set_connection_weight(0,1,0,1)
        prediction_vector = network.predict([1, 2])
        self.assertEqual(prediction_vector, [5])

    def test_complex_network_prediction(self):
        def non_linearization(x): return x
        network = NeuralNetwork([2, 3, 1], non_linearization)

        # layer 0 to 1 weights
        network.set_connection_weight(0,0,0,1)
        network.set_connection_weight(0,0,1,1)
        network.set_connection_weight(0,0,2,1)
        network.set_connection_weight(0,1,0,2)
        network.set_connection_weight(0,1,1,2)
        network.set_connection_weight(0,1,2,2)

        # layer 1 to 2 weights
        network.set_connection_weight(1,0,0,1)
        network.set_connection_weight(1,1,0,2)
        network.set_connection_weight(1,2,0,1)

        # layer 1 bias
        network.set_neuron_bias(1,0,1)
        network.set_neuron_bias(1,1,2)
        network.set_neuron_bias(1,2,3)

        # output layer bias
        network.set_neuron_bias(2,0,1)

        prediction_vector = network.predict([2, 4])
        self.assertEqual(prediction_vector, [49])

    def test_attributed_error_calculation_for_last_layer_is_correct(self):
        def non_linearization(x): return x
        network = NeuralNetwork([1, 1], non_linearization)
        expected_results_vector = Vector([0])
        network.set_connection_weight(0,0,0,1)
        network.set_neuron_bias(1,0,0)
        network.predict([1])
        network._set_last_layer_error(expected_results_vector)
        self.assertEqual(network.layers[-1].attributed_error_vector, Vector([1]))
