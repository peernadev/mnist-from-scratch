import math
from mnist_from_scratch.linalg import Vector
from mnist_from_scratch.activations import Sigmoid


class MeanSquaredError:
    def __init__(self):
        self.last_layer_attributed_error_func = self._attributed_error_vector_at_last_layer

    def attributed_error_vector_at_last_layer(self, activations_vector: Vector, predicted_vector: Vector, raw_z_values_vector, last_layer_non_linearization_func):
        return self.last_layer_attributed_error_func(activations_vector, predicted_vector, raw_z_values_vector, last_layer_non_linearization_func)

    @staticmethod
    def calc_loss(actual: Vector, predicted: Vector):
        def squared_err_loss(a, p) -> float:
            loss_vector_lst = []
            for a_val, p_val in zip(a, p):
                loss_vector_lst.append(a_val - p_val)

            loss = (Vector(loss_vector_lst).vector_len() ** 2) / (2 * len(a))
            return loss

        return squared_err_loss(actual, predicted)

    def _attributed_error_vector_at_last_layer(self, activations_vector: Vector, predicted_vector: Vector, raw_z_values_vector, last_layer_non_linearization_func):
        loss_func_gradient_wrt_dz = self._calc_loss_gradient_wrt_dz(activations_vector,
                                                                      predicted_vector)
        last_layer_attributed_error = loss_func_gradient_wrt_dz.hadamard_product(last_layer_non_linearization_func.prime(raw_z_values_vector))
        return last_layer_attributed_error

    @staticmethod
    def _calc_loss_gradient_wrt_dz(activations_vector: Vector, predicted_vector: Vector):
        return activations_vector.minus(predicted_vector)

class BinaryCrossEntropyError:
    def __init__(self):
        self.last_layer_attributed_error_func = self._attributed_error_vector_at_last_layer

    def attributed_error_vector_at_last_layer(self, activations_vector: Vector, predicted_vector: Vector,
                                              raw_z_values_vector, last_layer_non_linearization_func):
        return self.last_layer_attributed_error_func(activations_vector, predicted_vector, raw_z_values_vector,
                                                     last_layer_non_linearization_func)

    @staticmethod
    def calc_loss(actual: Vector, predicted: Vector):
        def binary_cross_entropy(a, p) -> float:
            # C =−[ylog(a)+(1−y)log(1−a)]
            loss_vector_lst = []
            for a_val, p_val in zip(a, p):
                eps = 1e-8
                a_val = min(max(a_val, eps), 1 - eps)
                loss_vector_lst.append(-(p_val * math.log(a_val) + (1 - p_val) * math.log(1 - a_val)))

            loss = (sum(loss_vector_lst) / (len(a)))
            return loss

        return binary_cross_entropy(actual, predicted)

    def _attributed_error_vector_at_last_layer(self, activations_vector: Vector, predicted_vector: Vector,
                                               raw_z_values_vector, last_layer_non_linearization_func):
        if isinstance(last_layer_non_linearization_func, Sigmoid):
            # simplifaction due to properties of BCE + Sigmoid
            return activations_vector.minus(predicted_vector)

        loss_func_gradient_wrt_dz = self._calc_loss_gradient_wrt_dz(activations_vector, predicted_vector)
        last_layer_attributed_error = loss_func_gradient_wrt_dz.hadamard_product(last_layer_non_linearization_func.prime(raw_z_values_vector))
        return last_layer_attributed_error

    @staticmethod
    def _calc_loss_gradient_wrt_dz(activations_vector: Vector, predicted_vector: Vector):
        return activations_vector.minus(predicted_vector)



