import math
class Matrix:
    def __init__(self, size: tuple[int, int]) -> None:
        self.rows = size[0]
        self.cols = size[1]
        self.matrix = self.init_matrix()

    def __iter__(self):
        return iter(self.matrix)

    def __str__(self):
        rt_str = '\r\n'
        for row in self.matrix:
            rt_str += "  " + str(row) + "\r\n"
        return rt_str

    def set_to(self, matrix_2d_list: list[list[float]]):
        self.matrix = matrix_2d_list

    def init_matrix(self):
        matrix = []
        for _ in range(self.rows):
            row = []
            for _ in range(self.cols):
                row.append(None)
            if row:
                matrix.append(row)
        return matrix

    def fetch_cell_val(self, input_col_idx: int, output_row_idx: int):
        return self.matrix[output_row_idx][input_col_idx]

    def set_cell_val(self, row_idx: int, col_idx : int, val: float):
        self.matrix[row_idx][col_idx] = val

    def transpose(self) -> 'Matrix':
        rows = self.rows
        cols = self.cols
        transposed_matrix = Matrix((cols, rows))
        for row_idx, row in enumerate(self.matrix):
            for col_idx, val in enumerate(row):
                transposed_matrix.set_cell_val(col_idx, row_idx, val)
        return transposed_matrix

    def multiply_by_vector(self, vector: 'Vector') -> 'Vector':
        if len(vector) != self.cols:
            raise ValueError("Vector must have same number of cols in matrix")
        product_vector = Vector([0] * self.rows)
        for row_idx, row in enumerate(self.matrix):
            for col_idx, val in enumerate(row):
                product_vector[row_idx] += val * vector[col_idx]
        return product_vector

class Vector:
    def __init__(self, vector_lst: list) -> None:
        self.size = len(vector_lst)
        self.vector = vector_lst

    def __getitem__(self, idx):
        return self.vector[idx]

    def __setitem__(self, idx, val):
        self.vector[idx] = val

    def __str__(self):
        return str(self.vector)

    def __len__(self):
        return self.size

    def __iter__(self):
        return iter(self.vector)

    def __copy__(self):
        return Vector(self.vector[:])

    def __eq__(self, other):
        for idx, val in enumerate(self.vector):
            if val != other.vector[idx]:
                return False

        return True

    def hadamard_product(self, vector_other: 'Vector') -> 'Vector':
        if len(vector_other) != self.size:
            raise ValueError("Vectors must be of the same size")

        product_vector_lst = []
        for idx, val in enumerate(self.vector):
            product_vector_lst.append(vector_other[idx] * val)
        return Vector(product_vector_lst)

    def minus (self, vector_other: 'Vector') -> 'Vector':
        if len(vector_other) != self.size:
            raise ValueError("Vectors must be of the same size")

        subtracted_vector_lst = []
        for idx, val in enumerate(self.vector):
            subtracted_vector_lst.append(val - vector_other[idx])
        return Vector(subtracted_vector_lst)

    def vector_len(self):
        comp_sum = 0
        for val in self.vector:
            comp_sum += val ** 2

        return math.sqrt(comp_sum)




