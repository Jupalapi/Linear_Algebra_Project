import numpy as numpy
from transformations import *

example_stock = np.array([[0.25, 0.30, 0.80]])
quarter_turn = np.pi / 2
angle = 0.9

# Rotations are orthogonal with determinant 1
for rotation in (rotation_about_x(0.7), rotation_about_y(0.7), rotation_about_z(0.7)):
    assert is_orthogonal(rotation)
    assert np.isclose(np.linalg.det(rotation), 1)

# Scaling is not orthogonal, and det = product of the factors
volatility_stress = scaling_matrix(1, 1.5, 1)
assert not is_orthogonal(volatility_stress)
assert np.isclose(np.linalg.det(volatility_stress), 1.5)

# Columns of the matrix are the images of e1, e2, e3
assert np.allclose(rotation_about_z(quarter_turn) @ [1, 0, 0], [0, 1, 0])

# Inverse of a rotation is its transpose (rotating the other way)
assert np.allclose(np.linalg.inv(rotation_about_z(0.7)), rotation_about_z(-0.7))

# General axis formula reduces to the identity matrix
assert np.allclose(rotation_about_axis([1, 0, 0], angle), rotation_about_x(angle))
assert np.allclose(rotation_about_axis([0, 1, 0], angle), rotation_about_y(angle))
assert np.allclose(rotation_about_axis([0, 0, 1], angle), rotation_about_z(angle))

# 120 degrees about (1,1,1) cycles the axes: e1 -> e2 -> e3 -> e1
assert np.allclose(rotation_about_axis([1, 1, 1], 2*np.pi/3),
                   [[0, 0, 1], [1, 0, 0], [0, 1, 0]])

assert np.allclose(apply_transformation(example_stock, reflection_about_plane("xy")), [[0.25, 0.30, -0.80]])
assert np.allclose(apply_transformation(example_stock, projection_onto_plane("xy")), [[0.25, 0.30, 0.00]])
assert np.allclose(apply_transformation(example_stock, shear_matrix(0, 1, 0.5)), [[0.25, 0.425, 0.80]])
print("hand example asserts passed")

# Properties table
matrices_to_describe = [
    ("Rotation z (45 deg)",       rotation_about_z(np.pi/4)),
    ("Scaling (volatility x1.5)", scaling_matrix(1, 1.5, 1)),
    ("Reflection xy-plane",       reflection_about_plane("xy")),
    ("Projection xy-plane",       projection_onto_plane("xy")),
    ("Shear (vol += 0.5*return)", shear_matrix(0, 1, 0.5)),
    ("Rotation about (1,1,1)",    rotation_about_axis([1, 1, 1], 1.0)),
]

properties_rows = []
for name, matrix in matrices_to_describe:
    describe_matrix(name, matrix)
    properties_rows.append(matrix_properties(name, matrix))

with open("properties_table.csv", "w", newline="") as properties_file:
    writer = csv.DictWriter(properties_file, fieldnames=["matrix", "det", "rank", "orthogonal", "invertible"])
    writer.writeheader()
    writer.writerows(properties_rows)
print("saved properties_table.csv")

# Hand example
#print(apply_transformation(example_stock, volatility_stress))
#print(apply_transformation(example_stock, rotation_about_z(quarter_turn)))


