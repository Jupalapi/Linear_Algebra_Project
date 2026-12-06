import numpy as np

PLANE_ZERO_AXIS = {"yz": 0, "xz": 1, "xy": 2}   # the axis perpendicular to each plane

def rotation_about_x(angle_radians):
    cosine, sine = np.cos(angle_radians), np.sin(angle_radians)
    return np.array([[1, 0,      0],
                     [0, cosine, -sine],
                     [0, sine,   cosine]])


def rotation_about_y(angle_radians):
    cosine, sine = np.cos(angle_radians), np.sin(angle_radians)
    return np.array([[ cosine, 0, sine],
                     [ 0,      1, 0],
                     [-sine,   0, cosine]])


def rotation_about_z(angle_radians):
    cosine, sine = np.cos(angle_radians), np.sin(angle_radians)
    return np.array([[cosine, -sine,   0],
                     [sine,    cosine, 0],
                     [0,       0,      1]])


def scaling_matrix(return_factor, volatility_factor, correlation_factor):
    return np.diag([return_factor, volatility_factor, correlation_factor])


# Each point is a ROW, so T(x) = Ax becomes points @ A.T
def apply_transformation(points, matrix):
    return points @ matrix.T


def is_orthogonal(matrix):
    return np.allclose(matrix.T @ matrix, np.eye(matrix.shape[0]))



def reflection_about_plane(plane):
    matrix = np.eye(3)
    matrix[PLANE_ZERO_AXIS[plane], PLANE_ZERO_AXIS[plane]] = -1
    return matrix


def projection_onto_plane(plane):
    matrix = np.eye(3)
    matrix[PLANE_ZERO_AXIS[plane], PLANE_ZERO_AXIS[plane]] = 0
    return matrix


def shear_matrix(source_axis, target_axis, factor):
    # axes: 0 = return, 1 = volatility, 2 = correlation
    # target coordinate gets factor * source coordinate added to it
    matrix = np.eye(3)
    matrix[target_axis, source_axis] = factor
    return matrix


def rotation_about_axis(axis, angle_radians):
    a, b, c = np.array(axis, dtype=float) / np.linalg.norm(axis)
    cosine, sine = np.cos(angle_radians), np.sin(angle_radians)
    one_minus_cosine = 1 - cosine
    return np.array([
        [a*a*one_minus_cosine + cosine,   a*b*one_minus_cosine - c*sine, a*c*one_minus_cosine + b*sine],
        [a*b*one_minus_cosine + c*sine,   b*b*one_minus_cosine + cosine, b*c*one_minus_cosine - a*sine],
        [a*c*one_minus_cosine - b*sine,   b*c*one_minus_cosine + a*sine, c*c*one_minus_cosine + cosine],
    ])


def describe_matrix(name, matrix):
    print(f"{name:28s} det={np.linalg.det(matrix):6.2f}  "
          f"rank={np.linalg.matrix_rank(matrix)}  "
          f"orthogonal={is_orthogonal(matrix)}  "
          f"invertible={not np.isclose(np.linalg.det(matrix), 0)}")

def matrix_properties(name, matrix):
    determinant = np.linalg.det(matrix)
    return {"matrix": name,
            "det": round(float(determinant), 3),
            "rank": int(np.linalg.matrix_rank(matrix)),
            "orthogonal": bool(is_orthogonal(matrix)),
            "invertible": bool(not np.isclose(determinant, 0))}
