import numpy as np
import streamlit as st
from transformations import *

st.title("Risk Return space: Matrix Transformations")

transformation_name = st.selectbox("Transformation", [
    "Crisis (volatility x1.5)",
    "Calm market(x0.8)",
    "Shear (return to volatility)",
    "Rotation 45 deg about z",
    "Reflection (xy-plane)",
    "Projection (xy-plane)",
])

if transformation_name == "Crisis (volatility x1.5)":
    selected_matrix = scaling_matrix(1, 1.5, 1)
elif transformation_name == "Calm market (x0.8)":
    selected_matrix = scaling_matrix(0.8, 0.8, 0.8)
elif transformation_name == "Shear (return to volatility)":
    selected_matrix = shear_matrix(0, 1, 0.5)
elif transformation_name == "Rotation 45 deg about z":
    selected_matrix = rotation_about_z(np.pi / 4)
elif transformation_name == "Reflection (xy-plane)":
    selected_matrix = reflection_about_plane("xy")
else:
    selected_matrix = projection_onto_plane("xy")

matrix_rank = np.linalg.matrix_rank(selected_matrix)

st.subheader("Matrix")
st.table(np.round(selected_matrix, 3))

st.write("Determinant:", round(float(np.linalg.det(selected_matrix)), 3))
st.write("Rank:", int(matrix_rank))
st.write("Orthogonal:", bool(is_orthogonal(selected_matrix)))
st.write("Invertible:", bool(matrix_rank == 3))