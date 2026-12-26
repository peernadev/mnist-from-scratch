from neural_network_two.data_structures.data_structures import *
from neural_network_two.math_formulas.math_formulas import *
import random

class Neuron:
    def __init__(self):
        self.activation = 0
        self.bias = random.uniform(-0.01, 0.01)
        self.attributed_error = 0
        self.raw_z_value = 0

    def set_activation(self, new_activation_val: float):
        self.activation = new_activation_val

    def set_bias(self, new_bias_val: float):
        self.bias = new_bias_val

    def get_bias(self):
        return self.bias

class NetworkLayer:
    def __init__(self, neurons: Vector, layer_idx: int):
        self.neurons = neurons
        self.layer_idx = layer_idx
        self.attributed_error_vector = None
        self.raw_z_values_vector = None
        self.non_linearize_func = Sigmoid()

    def get_non_linearize_func(self):
        return self.non_linearize_func

    def __len__(self):
        return len(self.neurons)

    def __getitem__(self, idx):
        return self.neurons[idx]

    def set_layer_biases(self, bias_gradients: Vector, learning_rate: float):
        for bias_gradient, neuron in zip(bias_gradients, self.neurons):
            previous_bias = neuron.get_bias()
            neuron.set_bias(previous_bias - bias_gradient * learning_rate)

    def get_layer_activations_vector(self):
        activation_vector_list = []
        for neuron in self.neurons:
            activation_vector_list.append(neuron.activation)
        return Vector(activation_vector_list)

    def set_neuron_activations(self, activations: Vector):
        for neuron_idx, neuron in enumerate(self.neurons):
            neuron.set_activation(activations[neuron_idx])

    def set_neuron_biases(self, biases: Vector):
        for neuron_idx, neuron in enumerate(self.neurons):
            neuron.set_bias(biases[neuron_idx])

    def set_attributed_err_vector(self, attributed_error: Vector):
        self.attributed_error_vector = attributed_error

        if len(attributed_error) != len(self.neurons):
            raise Exception("The attributed error vector length must be equal to the number of neurons in the layer")

        for idx, attributer_error in enumerate(attributed_error):
            self.neurons[idx].attributed_error = attributer_error

    def get_attributed_err_vector(self):
        return self.attributed_error_vector

    def set_raw_z_values_vector(self, raw_z_values: Vector):
        self.raw_z_values_vector = raw_z_values

        for idx, raw_z_value in enumerate(raw_z_values):
            self.neurons[idx].raw_z_value = raw_z_value

    def get_raw_z_values_vector(self):
        return self.raw_z_values_vector

class ConnectorMatrix:
    # represents a matrix of weights between neurons in the network
    def __init__(self, input_layer: NetworkLayer, output_layer: NetworkLayer):
        self._input_layer = input_layer
        self._output_layer = output_layer
        self.connection_weights_matrix = self._initialize_weights_matrix(
            Matrix((len(self._output_layer), len(self._input_layer))))

    def get_connection_weight(self, input_neuron_idx, output_neuron_idx):
        return self.connection_weights_matrix.fetch_cell_val(input_neuron_idx, output_neuron_idx)

    def get_connection_weight_matrix(self):
        return self.connection_weights_matrix

    def get_input_layer(self):
        return self._input_layer

    def get_output_layer(self):
        return self._output_layer

    def set_specific_weight(self, input_neuron_idx, output_neuron_idx, weight):
        self.connection_weights_matrix.set_cell_val(output_neuron_idx, input_neuron_idx, weight)

    def num_outputs(self):
        return len(self._output_layer)

    def num_inputs(self):
        return len(self._input_layer)

    def get_input_neuron_at_idx(self, idx: int):
        return self._input_layer.neurons[idx]

    def get_output_neuron_at_idx(self, idx: int):
        return self._output_layer.neurons[idx]

    def set_output_layer_error(self, error: Vector):
        self._output_layer.set_attributed_err(error)

    def feed_forward(self):
        new_activations_list = [0 for _ in range(len(self._output_layer))]
        for output_neuron_idx, output_neuron in enumerate(self._output_layer.neurons):
            for input_neuron_idx, input_neuron in enumerate(self._input_layer.neurons):
                new_activations_list[output_neuron_idx] += self.connection_weights_matrix.fetch_cell_val(input_neuron_idx,
                                                                                output_neuron_idx) * input_neuron.activation
            new_activations_list[output_neuron_idx] += output_neuron.bias
        self._output_layer.set_raw_z_values_vector(Vector(new_activations_list))
        non_linearize_func = self._output_layer.get_non_linearize_func()
        activations_vector = non_linearize_func.non_linearize(Vector(new_activations_list))
        self._output_layer.set_neuron_activations(activations_vector)

    @staticmethod
    def _initialize_weights_matrix(matrix: Matrix):
        for row_idx in range(matrix.rows):
            for col_idx in range(matrix.cols):
                matrix.set_cell_val(row_idx, col_idx, random.uniform(1, -1))
        return matrix

    def copy_matrix_frame(self):
        return ConnectorMatrix(self._input_layer, self._output_layer)

    def __str__(self):
        rt_str = '---------------------------------------------------'
        rt_str += "\r\n"
        rt_str += "WEIGHTS:" + str(self.connection_weights_matrix)
        rt_str += "--------------------------------------------------"
        return rt_str

    def __add__(self, other):
        if not isinstance(other, ConnectorMatrix):
            raise Exception("Can only add ConnectorMatrix objects")

        if self.num_inputs() != other.num_inputs() or self.num_outputs() != other.num_outputs():
            raise Exception("Can only add ConnectorMatrices with the same number of inputs and outputs")

        for row_idx, row in enumerate(self.connection_weights_matrix.matrix):
            for col_idx, val in enumerate(row):
                self.connection_weights_matrix.set_cell_val(row_idx, col_idx, val + other.connection_weights_matrix.fetch_cell_val(row_idx, col_idx))