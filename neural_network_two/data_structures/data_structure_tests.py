import unittest
from neural_network_two.data_structures.data_structures import *

class VectorTests(unittest.TestCase):
    def test_empty_vector_has_zero_size(self):
        empty_vector = Vector([])
        self.assertEqual(empty_vector.size, 0)

    def test_empty_vector_is_empty_list(self):
        empty_vector = Vector([])
        self.assertEqual(empty_vector.vector, [])

    def test_hammadard_product_outputs_vector(self):
        vector_one = Vector([1, 2, 3])
        vector_two = Vector([4, 5, 6])
        self.assertIsInstance(vector_one.hadamard_product(vector_two), Vector)

    def test_hammadard_product_of_empty_vector_is_empty_vector(self):
        vector_one = Vector([])
        vector_two = Vector([])
        product_vector = vector_one.hadamard_product(vector_two)
        self.assertEqual(product_vector.vector, [])

    def test_hammadard_product_of_two_vectors_is_correct(self):
        vector_one = Vector([1, 2, 3])
        vector_two = Vector([4, 5, 6])
        product_vector = vector_one.hadamard_product(vector_two)
        self.assertEqual(product_vector.vector, [4, 10, 18])

class MatrixTests(unittest.TestCase):
    def test_zero_by_zero_matrix_is_empty(self):
        self.zero_matrix = Matrix((0, 0))
        self.assertEqual(self.zero_matrix.matrix, [])

    def test_one_by_zero_matrix_is_empty(self):
        one_row_matrix_by_zero = Matrix((1, 0))
        one_col_matrix_by_zero = Matrix((0, 1))
        self.assertEqual(one_row_matrix_by_zero.matrix, [])
        self.assertEqual(one_col_matrix_by_zero.matrix, [])

    def test_one_row_matrix_has_one_row(self):
        one_row_matrix = Matrix((1, 3))
        self.assertEqual(len(one_row_matrix.matrix), 1)

    def test_one_col_matrix_has_one_col(self):
        one_col_matrix = Matrix((3, 1))
        self.assertEqual(len(one_col_matrix.matrix[0]), 1)

    def test_cell_val_in_matrix_can_be_fetched(self):
        matrix = Matrix((3, 3))
        cell_val = matrix.matrix[0][0]
        self.assertEqual(matrix.fetch_cell_val(0, 0), cell_val)

    def test_cell_val_in_matrix_can_be_set(self):
        matrix = Matrix((3, 3))
        matrix.set_cell_val(0, 0, 102)
        self.assertEqual(matrix.fetch_cell_val(0, 0), 102)

    def test_non_empty_matrix_multiply_by_empty_vector(self):
        matrix = Matrix((3, 3))
        vector = Vector([])
        with self.assertRaises(ValueError):
            matrix.multiply_by_vector(vector)

    def test_matrix_multiplication_by_vector(self):
        matrix = Matrix((3, 3))
        matrix.set_to([[6, 2, 4], [-1, 4, 3], [-2, 9, 3]])
        vector = Vector([4, -2, 1])
        product_vector = matrix.multiply_by_vector(vector)
        self.assertEqual(product_vector.vector, [24, -9, -23])

    def test_matrix_transpose_outputs_matrix_with_correct_dimensions(self):
        matrix = Matrix((4, 3))
        transposed_matrix = matrix.transpose()
        self.assertEqual(transposed_matrix.rows, 3)
        self.assertEqual(transposed_matrix.cols, 4)

    def test_matrix_transpose_outputs_matrix_with_correct_values(self):
        matrix = Matrix((4, 3))
        matrix.set_to([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]])
        transposed_matrix = matrix.transpose()
        self.assertEqual(transposed_matrix.matrix, [[1, 4, 7, 10], [2, 5, 8, 11], [3, 6, 9, 12]])
