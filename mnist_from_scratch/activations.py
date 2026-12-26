import math
from mnist_from_scratch.linalg import Vector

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

