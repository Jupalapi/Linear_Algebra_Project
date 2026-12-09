import numpy as np
import pandas as pd
import streamlit as st
from market_data import *
from plots import plot_points_3d, compare_points_3d
from transformations import *

st.set_page_config(page_title="Risk Return space", layout="wide")
st.title("Risk Return space: Matrix Transformations")

#Matrices (the same ones used in Project.py)
volatility_stretch_matrix = scaling_matrix(1, 1.2, 1)
volatility_stress_matrix = scaling_matrix(1, 1.5, 1)
rotation_matrix = rotation_about_z(np.pi / 4)
rotation_angle_radians = np.deg2rad(60)

#name: (matrix, space, finance reading)
#space "real" = real units (scenarios), "z" = z-scores (rotations and compositions)
transformations = {
    "Crisis (volatility x1.5)": (volatility_stress_matrix, "real",
        "Volatility grows 50%. Return and correlation do not change."),
    "Calm market (x0.8)": (scaling_matrix(0.8, 0.8, 0.8), "real",
        "Return, volatility and correlation all shrink to 80%."),
    "Shear (return to volatility)": (shear_matrix(0, 1, 0.5), "real",
        "Volatility grows with return: new volatility = volatility + 0.5 x return."),
    "Reflection (xy-plane)": (reflection_about_plane("xy"), "real",
        "Correlation changes sign (like going short). Distances are preserved."),
    "Projection (xy-plane)": (projection_onto_plane("xy"), "real",
        "Ignores the market link: correlation becomes 0. Information is lost and it cannot be undone."),
    "Stretch volatility x1.2": (volatility_stretch_matrix, "z",
        "Volatility axis stretched by 1.2, measured in z-scores (distance from the average stock)."),
    "Rotation 45 deg about z": (rotation_matrix, "z",
        "Mixes return and volatility into composite axes. Distances are preserved."),
    "Rotation 60 deg about x (return)": (rotation_about_x(rotation_angle_radians), "z",
        "Return stays fixed, volatility and correlation are mixed. Distances are preserved."),
    "Rotation 60 deg about y (volatility)": (rotation_about_y(rotation_angle_radians), "z",
        "Volatility stays fixed, return and correlation are mixed. Distances are preserved."),
    "Rotation 60 deg about z (correlation)": (rotation_about_z(rotation_angle_radians), "z",
        "Correlation stays fixed, return and volatility are mixed. Distances are preserved."),
    "Rotation 120 deg about (1,1,1)": (rotation_about_axis([1, 1, 1], 2 * np.pi / 3), "z",
        "Cycles the three axes (return, volatility, correlation) around the diagonal. Distances are preserved."),
    "Stretch 1.2 then rotate 45 deg": (rotation_matrix @ volatility_stretch_matrix, "z",
        "Stretch first, then rotate. As a matrix: rotation @ stretch."),
    "Stretch 1.5 then rotate 45 deg": (rotation_matrix @ volatility_stress_matrix, "z",
        "Stress volatility, then change viewpoint."),
    "Rotate 45 deg then stretch 1.5": (volatility_stress_matrix @ rotation_matrix, "z",
        "Change viewpoint, then stress volatility. Not the same as the previous one."),
}

#Build your own: one step of a custom scenario (every widget has a key made from the step number)
reflection_planes = {"xy": "xy-plane (flips correlation)", "xz": "xz-plane (flips volatility)", "yz": "yz-plane (flips return)"}
projection_planes = {"xy": "xy-plane (drops correlation)", "xz": "xz-plane (drops volatility)", "yz": "yz-plane (drops return)"}

def custom_step(step_number):
    step_type = st.selectbox(f"Step {step_number + 1}", ["Stretch / shrink", "Rotation", "Shear", "Reflection", "Projection", "Custom 3x3 matrix"], key=f"step_type_{step_number}")

    if step_type == "Stretch / shrink":
        st.caption("A factor of 1 leaves that axis unchanged. Example: volatility factor 7 = stretch volatility by x7.")
        return_column, volatility_column, correlation_column = st.columns(3)
        return_factor = return_column.number_input("Return factor", value=1.0, step=0.1, key=f"return_factor_{step_number}")
        volatility_factor = volatility_column.number_input("Volatility factor", value=1.0, step=0.1, key=f"volatility_factor_{step_number}")
        correlation_factor = correlation_column.number_input("Correlation factor", value=1.0, step=0.1, key=f"correlation_factor_{step_number}")
        return scaling_matrix(return_factor, volatility_factor, correlation_factor), f"stretch ({return_factor:g}, {volatility_factor:g}, {correlation_factor:g})"

    if step_type == "Rotation":
        rotation_axis = st.selectbox("Rotate about", ["return (x)", "volatility (y)", "correlation (z)", "custom axis"], key=f"rotation_axis_{step_number}")
        angle_degrees = st.number_input("Angle (degrees)", value=45.0, step=5.0, key=f"angle_{step_number}")
        angle_radians = np.deg2rad(angle_degrees)
        if rotation_axis == "return (x)":
            return rotation_about_x(angle_radians), f"rotate {angle_degrees:g} deg about x"
        if rotation_axis == "volatility (y)":
            return rotation_about_y(angle_radians), f"rotate {angle_degrees:g} deg about y"
        if rotation_axis == "correlation (z)":
            return rotation_about_z(angle_radians), f"rotate {angle_degrees:g} deg about z"
        axis_return_column, axis_volatility_column, axis_correlation_column = st.columns(3)
        axis_return = axis_return_column.number_input("Axis: return part", value=1.0, key=f"axis_return_{step_number}")
        axis_volatility = axis_volatility_column.number_input("Axis: volatility part", value=1.0, key=f"axis_volatility_{step_number}")
        axis_correlation = axis_correlation_column.number_input("Axis: correlation part", value=1.0, key=f"axis_correlation_{step_number}")
        if axis_return == 0 and axis_volatility == 0 and axis_correlation == 0:
            st.error("The axis cannot be (0, 0, 0). Change at least one number.")
            st.stop()
        return rotation_about_axis([axis_return, axis_volatility, axis_correlation], angle_radians), f"rotate {angle_degrees:g} deg about ({axis_return:g}, {axis_volatility:g}, {axis_correlation:g})"

    if step_type == "Shear":
        shear_axes = ["return", "volatility", "correlation"]
        source_axis = st.selectbox("Source axis (pushes)", shear_axes, index=0, key=f"shear_source_{step_number}")
        target_axis = st.selectbox("Target axis (gets moved)", shear_axes, index=1, key=f"shear_target_{step_number}")
        shear_factor = st.number_input("Factor", value=0.5, step=0.1, key=f"shear_factor_{step_number}")
        if source_axis == target_axis:
            st.error("A shear needs two different axes. Change the source or the target.")
            st.stop()
        return shear_matrix(shear_axes.index(source_axis), shear_axes.index(target_axis), shear_factor), f"shear ({target_axis} += {shear_factor:g} x {source_axis})"

    if step_type == "Reflection":
        reflection_plane = st.selectbox("Reflect about", list(reflection_planes), format_func=reflection_planes.get, key=f"reflection_plane_{step_number}")
        return reflection_about_plane(reflection_plane), f"reflect about {reflection_plane}-plane"

    if step_type == "Projection":
        projection_plane = st.selectbox("Project onto", list(projection_planes), format_func=projection_planes.get, key=f"projection_plane_{step_number}")
        return projection_onto_plane(projection_plane), f"project onto {projection_plane}-plane"

    st.caption("Type your own numbers. Each row is one output coordinate, each column one input coordinate.")
    matrix_table = st.data_editor(pd.DataFrame(np.eye(3), index=axis_names, columns=axis_names), key=f"custom_matrix_{step_number}")
    custom_matrix = matrix_table.to_numpy(dtype=float)
    if np.isnan(custom_matrix).any():
        st.error("Every cell needs a number.")
        st.stop()
    return custom_matrix, "custom matrix"

mode = st.radio("Mode", ["Preset scenarios", "Build your own"], horizontal=True)

if mode == "Preset scenarios":
    transformation_name = st.selectbox("Transformation", list(transformations))
    selected_matrix, space, finance_reading = transformations[transformation_name]
else:
    space_choice = st.radio("Space", ["z-scores (best for rotations)", "Real units (best for scenarios)"], horizontal=True)
    space = "z" if space_choice.startswith("z") else "real"
    number_of_steps = st.slider("Number of steps", 1, 3, 1)

    selected_matrix = np.eye(3)
    step_names = []
    for step_number in range(number_of_steps):
        step_matrix, step_name = custom_step(step_number)
        selected_matrix = step_matrix @ selected_matrix
        step_names.append(step_name)
        st.divider()

    transformation_name = " then ".join(step_names)
    finance_reading = "Your own scenario. Steps are applied in the order shown, so the matrix is the last step times ... times the first step."

if space == "real":
    original_points, point_labels = stock_points, axis_names
else:
    original_points, point_labels = standardized_points, standardized_axis_names

transformed_points = apply_transformation(original_points, selected_matrix)

if space == "real":
    #Keep values in valid ranges (volatility >= 0, correlation in [-1, 1])
    points_before_clip = transformed_points.copy()
    transformed_points[:, 1] = np.maximum(transformed_points[:, 1], 0)
    transformed_points[:, 2] = np.clip(transformed_points[:, 2], -1, 1)
    stocks_clipped = int((~np.isclose(points_before_clip, transformed_points)).any(axis=1).sum())
    if stocks_clipped > 0:
        st.warning(f"{stocks_clipped} stocks left the valid range (volatility below 0 or correlation outside [-1, 1]) and were clipped back, so the plot is not an exact matrix transformation for them. Try z-scores for rotations.")

transformation_tab, order_tab, original_tab = st.tabs(["Transformation", "Order matters", "Original data"])

with transformation_tab:
    st.write(finance_reading)
    st.caption("Space: real units" if space == "real" else "Space: z-scores (centered at the average stock)")
    st.caption("Gray = original, red = transformed, lines connect each stock to its new position.")

    figure = compare_points_3d(original_points, transformed_points, stock_tickers, point_labels, transformation_name)
    st.plotly_chart(figure)

    matrix_rank = np.linalg.matrix_rank(selected_matrix)
    matrix_column, properties_column = st.columns(2)

    with matrix_column:
        st.subheader("Matrix")
        st.table(pd.DataFrame(np.round(selected_matrix, 3) + 0.0, index=axis_names, columns=axis_names))
        if matrix_rank == 3:
            st.subheader("Inverse matrix")
            st.table(pd.DataFrame(np.round(np.linalg.inv(selected_matrix), 3) + 0.0, index=axis_names, columns=axis_names))
        else:
            st.subheader("Inverse matrix")
            st.write("Does not exist: the rank is below 3, so different stocks land on the same point.")

    with properties_column:
        st.subheader("Properties")
        st.write(f"Determinant: {round(float(np.linalg.det(selected_matrix)), 3)}")
        st.write(f"Rank: {int(matrix_rank)}")
        st.write(f"Orthogonal (preserves distances): {bool(is_orthogonal(selected_matrix))}")
        st.write(f"Invertible: {bool(matrix_rank == 3)}")

with order_tab:
    stretch_then_rotate_matrix = rotation_matrix @ volatility_stress_matrix
    rotate_then_stretch_matrix = volatility_stress_matrix @ rotation_matrix

    stretch_then_rotate_points = apply_transformation(standardized_points, stretch_then_rotate_matrix)
    rotate_then_stretch_points = apply_transformation(standardized_points, rotate_then_stretch_matrix)

    st.write("Stress volatility then rotate, against rotate then stress volatility (z-scores).")
    st.caption("Gray = stretch then rotate, red = rotate then stretch. The legend says Original and Transformed, but both sets are transformed.")

    order_figure = compare_points_3d(stretch_then_rotate_points, rotate_then_stretch_points, stock_tickers, standardized_axis_names, "Order matters: stretch then rotate (gray) vs rotate then stretch (red)")
    st.plotly_chart(order_figure)

    order_difference = np.linalg.norm(stretch_then_rotate_matrix - rotate_then_stretch_matrix)
    st.write(f"||AB - BA|| = {round(float(order_difference), 3)}")
    st.write(f"det of each: {round(float(np.linalg.det(stretch_then_rotate_matrix)), 3)} and {round(float(np.linalg.det(rotate_then_stretch_matrix)), 3)}")

with original_tab:
    st.write("The 30 stocks as points in (return, volatility, correlation with the market), in real units.")
    original_figure = plot_points_3d(stock_points, stock_tickers, sector_of_ticker, axis_names, "Risk Return space")
    st.plotly_chart(original_figure)
