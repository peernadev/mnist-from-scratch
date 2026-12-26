from neural_network_two.network_structures.network_structures import *
from neural_network_two.math_formulas.math_formulas import *

class NeuralNetwork:
    def __init__(self, layers_size_list: list, default_non_linearization_func: callable):
        self.non_linearization = default_non_linearization_func
        self.layers_size_list = layers_size_list
        self.layers = self.init_layers_list()
        self.weight_matrices = self.init_weight_matrices()
        self.gradient_weight_matrices = []
        self.gradient_bias_vectors = []
        self.learning_alpha = 0.05
        self.loss_func = MeanSquaredError()
        self.batch_size = 1

    def init_weight_matrices(self):
        weight_matrices = []
        for layer_idx in range(len(self.layers) - 1):
            layer_from = self.layers[layer_idx]
            layer_to = self.layers[layer_idx + 1]
            weight_matrix = ConnectorMatrix(layer_from, layer_to)
            weight_matrices.append(weight_matrix)

        return weight_matrices

    def init_layers_list(self):
        layers = []
        for idx, layer_size in enumerate(self.layers_size_list):
            neurons_list = [Neuron() for _ in range(layer_size)]
            neurons_vector = Vector(neurons_list)
            layer = NetworkLayer(neurons_vector, idx)
            layers.append(layer)

        return layers

    def train(self, training_data: list):
        batch_idx = 0
        loss_list = []

        for input_vals, expected_results in training_data:
            prediction = self.predict(input_vals)
            prediction_vector = Vector(prediction)
            expected_results_vector = Vector(expected_results)
            loss = self.loss_func.calc_loss(prediction_vector, expected_results_vector)
            loss_list.append(loss)

            if batch_idx == 200:
                print("average loss over 200 times: ", sum(loss_list) / len(loss_list))
                loss_list.clear()
                batch_idx = 0

            self.backpropagate_error(prediction_vector, expected_results_vector)
            self.apply_gradient_descent()

            batch_idx += 1

    def backpropagate_error(self, prediction_vector, expected_results_vector):
        self._set_last_layer_error(prediction_vector, expected_results_vector)
        for output_layer_idx, output_layer in reversed(list(enumerate(self.layers))):
            input_layer = self.layers[output_layer_idx - 1]
            if output_layer_idx == 1:
                break

            input_layer_raw_z_values_vector = input_layer.get_raw_z_values_vector()
            transposed_output_weight_matrix = self.weight_matrices[output_layer_idx - 1].get_connection_weight_matrix().transpose()
            output_layer_attributed_error_vector = output_layer.get_attributed_err_vector()
            _first_term = transposed_output_weight_matrix.multiply_by_vector(output_layer_attributed_error_vector)
            non_linearize_prime = input_layer.get_non_linearize_func().prime
            _second_term = non_linearize_prime(input_layer_raw_z_values_vector)
            input_layer_attributed_error_vector = _first_term.hadamard_product(_second_term)

            input_layer.set_attributed_err_vector(input_layer_attributed_error_vector)

    def apply_gradient_descent(self):
        self.apply_weight_gradients()
        self.apply_bias_gradients()

    def apply_bias_gradients(self):
        for layer_idx in range(1, len(self.layers[1: ])):
            layer = self.layers[layer_idx]
            biases_vector = layer.attributed_error_vector.__copy__()
            layer.set_layer_biases(biases_vector, self.learning_alpha)

    def apply_weight_gradients(self):
        for connector_weight_matrix in self.weight_matrices:
            output_layer = connector_weight_matrix.get_output_layer()
            for row_output_idx in range(len(connector_weight_matrix.get_output_layer())):
                for col_input_idx in range(len(connector_weight_matrix.get_input_layer())):
                    input_neuron_activation = connector_weight_matrix.get_input_neuron_at_idx(col_input_idx).activation
                    neuron_to_attributed_error = output_layer.get_attributed_err_vector()[row_output_idx]
                    weight_gradient = input_neuron_activation * neuron_to_attributed_error

                    previous_weight = connector_weight_matrix.get_connection_weight(col_input_idx, row_output_idx)
                    connector_weight_matrix.set_specific_weight(col_input_idx, row_output_idx, previous_weight - weight_gradient * self.learning_alpha)


    def _set_last_layer_error(self, prediction_vector, expected_results_vector):
        last_layer = self.layers[-1]
        last_layer_attributed_error = self.calc_last_layer_attributed_error_vector(
            expected_results_vector,
            last_layer,
            prediction_vector)
        last_layer.set_attributed_err_vector(last_layer_attributed_error)

    def calc_last_layer_attributed_error_vector(self, expected_results_vector, last_layer, prediction_vector) -> Vector:
        raw_z_value_vector = last_layer.get_raw_z_values_vector()
        last_layer_nonlinearize_func = last_layer.get_non_linearize_func()
        last_layer_attributed_error = self.loss_func.attributed_error_vector_at_last_layer(prediction_vector,
                                                                                           expected_results_vector,
                                                                                           raw_z_value_vector,
                                                                                           last_layer_nonlinearize_func)
        return last_layer_attributed_error

    def predict(self, input_list: list):
        input_layer = self.layers[0]
        input_vector = Vector(input_list)
        input_layer.set_neuron_activations(input_vector)
        for weight_matrix in self.weight_matrices:
            weight_matrix.feed_forward()
        output_layer = self.layers[-1]
        return list(output_layer.get_layer_activations_vector())

    def set_neuron_bias(self, layer_idx: int, neuron_idx: int, bias_val: float):
        self.layers[layer_idx][neuron_idx].set_bias(bias_val)

    def set_connection_weight(self, layer_from_idx: int, neuron_from_idx: int, neuron_to_idx: int, weight_val: float):
        self.weight_matrices[layer_from_idx].set_specific_weight(neuron_from_idx, neuron_to_idx, weight_val)

    def set_layer_non_linearization(self, layer_idx: int, non_linearization_func: "non_linearization_object"):
        self.layers[layer_idx].non_linearize_func = non_linearization_func

    def set_loss_func(self, loss_func: "loss_function_object"):
        self.loss_func = loss_func

    def __str__(self):
        rt_str = ""
        for connec_matrix in self.weight_matrices:
            rt_str += str(connec_matrix)
        return rt_str