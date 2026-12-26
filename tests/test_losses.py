import unittest
from mnist_from_scratch.activations import *
from mnist_from_scratch.losses import *

class CostFunctionTests(unittest.TestCase):
    def test_cost_function_on_one_output_vector(self):
        predicted = Vector([2.8])
        expected = Vector([3])
        self.assertAlmostEqual(calc_loss(predicted, expected), 0.02)

    def test_cost_function_on_three_output_vector(self):
        predicted = Vector([1, 0, 1])
        expected = Vector([0.8, 0.3, 0.4])
        self.assertAlmostEqual(calc_loss(predicted, expected), 0.0816666666)