import math
from neural_network_two.data_structures.data_structures import Vector

class Sigmoid:
    def __init__(self):
        self.non_linearize_func = self._sigmoid
        self.prime = self._prime

    def non_linearize(self, z_values_vector: Vector) -> Vector:
        return self.non_linearize_func(z_values_vector)

    def non_linearize_prime(self, z_values_vector: Vector) -> Vector:
        return self.prime(z_values_vector)

    @staticmethod
    def _sigmoid(z_values_vector: Vector) -> Vector:
        def func(val):
            x = val
            if val < -100:
                x = -100
            if val > 100:
                x = 100
            return 1 / (1 + math.exp(-x))

        return Vector([func(val) for val in z_values_vector])


    def _prime(self, z_values_vector: Vector):
        one_vector = Vector([1 for _ in range(len(z_values_vector))])
        return self._sigmoid(z_values_vector).hadamard_product(one_vector.minus(self._sigmoid(z_values_vector)))

class Tanh:
    def __init__(self):
        self.non_linearize_func = self._tanh
        self.prime = self._prime

    def non_linearize(self, z_values_vector: Vector) -> Vector:
        return self.non_linearize_func(z_values_vector)

    def non_linearize_prime(self, z_values_vector: Vector) -> Vector:
        return self.prime(z_values_vector)

    @staticmethod
    def _tanh(z_values_vector: Vector):
        def func(x):
            return math.tanh(x)
        return Vector([func(val) for val in z_values_vector])

    def _prime(self, z_values_vector: Vector):
        one_vector = Vector([1 for _ in range(len(z_values_vector))])
        return one_vector.minus(self._tanh(z_values_vector).hadamard_product(self._tanh(z_values_vector)))

class ReLU:
    def __init__(self):
        self.non_linearize_func = self._ReLU
        self.prime = self._prime

    def non_linearize(self, z_values_vector: Vector) -> Vector:
        return self.non_linearize_func(z_values_vector)

    def non_linearize_prime(self, z_values_vector: Vector) -> Vector:
        return self.prime(z_values_vector)

    @staticmethod
    def _ReLU(z_values_vector: Vector):
        def func(x):
            return max(0, x)

        return Vector([func(val) for val in z_values_vector])

    @staticmethod
    def _prime(z_values_vector: Vector):
        def func(x):
            return 1 if x > 0 else 0
        return Vector([func(val) for val in z_values_vector])

class Softmax:
    def __init__(self):
        self.non_linearize_func = self._softmax
        self.prime = self._prime

    def non_linearize(self, z_values_vector: Vector) -> Vector:
        return self.non_linearize_func(z_values_vector)

    def non_linearize_prime(self, z_values_vector: Vector) -> Vector:
        return self.prime(z_values_vector)

    @staticmethod
    def _softmax(z_values_vector: Vector):
        def func(x):
            return max(0, x)

        return Vector([func(val) for val in z_values_vector])

    @staticmethod
    def _prime(z_values_vector: Vector):
        def func(x):
            return 1 if x > 0 else 0

        return Vector([func(val) for val in z_values_vector])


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



