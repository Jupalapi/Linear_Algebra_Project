import numpy as np 
from market_data import * 
from plots import plot_points_3d, compare_points_3d
from transformations import * 

#3D plot
## Polished Plot
original_figure = plot_points_3d(stock_points, stock_tickers, sector_of_ticker, axis_names, "Risk Return space")
original_figure.write_html("original_plot.html")

volatility_stretch_matrix = scaling_matrix(1, 1.2, 1)
stretched_points = apply_transformation(standardized_points,volatility_stretch_matrix)

rotation_matrix = rotation_about_z(np.pi / 4)
rotated_points = apply_transformation(standardized_points, rotation_matrix)

scale_then_rotate_matrix = rotation_matrix @ volatility_stretch_matrix
scaled_and_rotated_points = apply_transformation(standardized_points, scale_then_rotate_matrix)

for points, name in [(stretched_points, "stretched"), (rotated_points, "rotated"), (scaled_and_rotated_points, "scaled_and_rotated")]:
    figure = compare_points_3d(standardized_points, points, stock_tickers, standardized_axis_names, f"standardized points: original vs {name}")
    figure.write_html(f"compare_{name}.html")
    print(f"saved compare_{name}.html")

def pairwise_distance(points):
    differences = points[:, None, :] - points [None, :, :]
    return np.linalg.norm(differences, axis=2)

original_distances = pairwise_distance(standardized_points)

print("rotation preserves distances:", np.allclose(original_distances, pairwise_distance(rotated_points)))
print("Scaling preserves distances:", np.allclose(original_distances, pairwise_distance(stretched_points)))
print("det(rotation) =", np.linalg.det(rotation_matrix))
print("det(stretch) =", np.linalg.det(volatility_stretch_matrix))
print("rotation orthogonal?", is_orthogonal(rotation_matrix))
print("stretch orthogonal?", is_orthogonal(volatility_stretch_matrix))

#Rotations about each axis
rotation_angle_degrees = 60
rotation_angle_radians = np.deg2rad(rotation_angle_degrees)

rotation_matrices_by_axis = {
    "x_return" : rotation_about_x(rotation_angle_radians),
    "y_volatility" : rotation_about_y(rotation_angle_radians),
    "z_correlation" : rotation_about_z(rotation_angle_radians)
}

for axis_name, matrix in rotation_matrices_by_axis.items():
    points_after_rotation = apply_transformation(standardized_points, matrix)
    figure = compare_points_3d(standardized_points, points_after_rotation, stock_tickers, standardized_axis_names, f"rotation of {rotation_angle_degrees} degrees about {axis_name}")
    figure.write_html(f"rotation_about_{axis_name}.html")
    print(f"saved rotation_about_{axis_name}.html")

diagonal_rotation_matrix = rotation_about_axis([1,1,1], 2 * np.pi / 3)
points_after_diagonal_rotation = apply_transformation(standardized_points, diagonal_rotation_matrix)
figure = compare_points_3d(standardized_points, points_after_diagonal_rotation, stock_tickers, standardized_axis_names, "Rotation of 120 degrees about (1,1,1)")
figure.write_html("rotation_about_diagonal.html")
print("saved rotation_about_diagonal.html")

print("Average absolute change per coordinate (z-scores):")
for axis_name, matrix in rotation_matrices_by_axis.items():
    points_after_rotation = apply_transformation(standardized_points, matrix)
    average_change_per_axis = np.abs(points_after_rotation - standardized_points).mean(axis=0)
    print(f"  about {axis_name:14s} return={average_change_per_axis[0]:.3f}  volatility={average_change_per_axis[1]:.3f}  correlation={average_change_per_axis[2]:.3f}")

#Checks
assert stock_points.shape ==(len(stock_tickers), 3)
assert not np.isnan(stock_points).any(), "Missing Data: drop the affected ticker"
assert (annualized_volatility > 0).all()
assert correlation_with_market.between(-1,1).all()
assert np.allclose(standardized_points.mean(axis = 0), 0)
assert np.allclose(standardized_points.std(axis = 0), 1)

#examples
example_stock = np.array([0.25, 0.30, 0.80])

volatility_stress_matrix = np.diag([1, 1.5, 1])

rotation_angle = np.pi / 2
quarter_turn_about_z = np.array([
    [np.cos(rotation_angle), -np.sin(rotation_angle), 0],
    [np.sin(rotation_angle),  np.cos(rotation_angle), 0],
    [0,                       0,                      1],
])

for axis_index, (axis_name, matrix) in enumerate(rotation_matrices_by_axis.items()):
    points_after_rotation = apply_transformation(standardized_points, matrix)
    assert np.allclose(points_after_rotation[:, axis_index], standardized_points[:, axis_index]), f"{axis_name} axis should stay fixed"
    assert np.allclose(pairwise_distance(points_after_rotation), original_distances), f"{axis_name} rotation should preserve distances"

diagonal_point = np.array([1.0, 1.0, 1.0])
assert np.allclose(diagonal_rotation_matrix @ diagonal_point, diagonal_point)
assert np.allclose(rotation_about_z(0.4) @ rotation_about_z(0.5), rotation_about_z(0.9))

rotation_x_then_z = rotation_about_z(0.7) @ rotation_about_x(0.7)
rotation_z_then_x = rotation_about_x(0.7) @ rotation_about_z(0.7)

print("After volatility stress:", volatility_stress_matrix @ example_stock)
print("After 90° rotation about z:", quarter_turn_about_z @ example_stock)
print("Same-axis rotations commute:", np.allclose(rotation_about_z(0.4) @ rotation_about_z(0.5), rotation_about_z(0.5) @ rotation_about_z(0.4)))
print("x and z rotations commute:", np.allclose(rotation_x_then_z, rotation_z_then_x))
print("Difference between the two orders:", np.linalg.norm(rotation_x_then_z - rotation_z_then_x).round(3))

first_stock_ticker = stock_tickers[0]
first_stock_point = standardized_points[0]

print("Hand check for", first_stock_ticker)
print("Original (z-scores):         ", first_stock_point.round(3))
print("After volatility stretch:    ", stretched_points[0].round(3))
print("Length before:", np.linalg.norm(first_stock_point).round(3))
print("After 45 degree z rotation:  ", rotated_points[0].round(3))
print("After 60 degree x rotation:  ", apply_transformation(standardized_points, rotation_about_x(rotation_angle_radians))[0].round(3))

#Crisis: volatility x1.5
crisis_matrix = scaling_matrix(1, 1.5, 1)
crisis_points = apply_transformation(stock_points, crisis_matrix)

#Calm market: contraction 0.8
calm_matrix = scaling_matrix(0.8, 0.8, 0.8)
calm_points = apply_transformation(stock_points, calm_matrix)

#Shear: volatility grows with return (source axis 0 = return, target axis 1 = volatility)
return_to_volatility_shear_matrix = shear_matrix(0, 1, 0.5)
shear_points = apply_transformation(stock_points, return_to_volatility_shear_matrix)

print("Crisis matrix:\n", crisis_matrix)
print("Calm matrix:\n", calm_matrix)
print("Shear matrix:\n", return_to_volatility_shear_matrix)

assert np.allclose(crisis_points[:, 1], 1.5 * stock_points[:, 1])
assert np.allclose(crisis_points[:, [0, 2]], stock_points[:, [0, 2]])
assert np.allclose(calm_points, 0.8 * stock_points)
assert np.allclose(shear_points[:, 1], stock_points[:, 1] + 0.5 * stock_points[:, 0])
assert np.allclose(shear_points[:, [0, 2]], stock_points[:, [0, 2]])

#Keep values in valid ranges (volatility >= 0, correlation in [-1, 1])
for scenario_points in (crisis_points, calm_points, shear_points):
    scenario_points[:, 1] = np.maximum(scenario_points[:, 1], 0)
    scenario_points[:, 2] = np.clip(scenario_points[:, 2], -1, 1)

scenarios = [
    (crisis_points, "crisis", "Crisis: volatility x1.5"),
    (calm_points, "Calm", "calm market: contraction of 0.8"),
    (shear_points, "shear", "Shear: volatility grows with return"),
]

for scenario_points, scenario_name, scenario_title in scenarios:
    figure = compare_points_3d(stock_points, scenario_points, stock_tickers, axis_names, scenario_title)
    figure.write_html(f"{scenario_name}scenario.html")
    print(f"saved {scenario_name}scenario.html")

scenario_points_by_name = {"crisis": crisis_points, "calm": calm_points, "shear": shear_points}

displacement_table = pd.DataFrame(index=stock_tickers)
displacement_table["sector"] = displacement_table.index.map(sector_of_ticker)
for scenario_name, scenario_points in scenario_points_by_name.items():
    displacement_table[scenario_name] = np.linalg.norm(scenario_points - stock_points, axis=1)

for scenario_name in scenario_points_by_name:
    print(f"\nTop 5 most affected - {scenario_name}")
    print(displacement_table[[scenario_name, "sector"]].sort_values(scenario_name, ascending=False).head(5).round(3))

print("\nAverage displacement per sector")
print(displacement_table.groupby("sector")[list(scenario_points_by_name)].mean().round(3))

assert np.allclose(displacement_table["crisis"], 0.5 * stock_points[:, 1])
assert np.allclose(displacement_table["shear"], 0.5 * np.abs(stock_points[:, 0]))
assert np.allclose(displacement_table["calm"], 0.2 * np.linalg.norm(stock_points, axis=1))

displacement_table.round(4).to_csv("displacement_table.csv")
print("saved displacement_table.csv")

tech_crisis = displacement_table[displacement_table["sector"] == "Tech"]["crisis"].mean()
utilities_crisis = displacement_table[displacement_table["sector"] == "Utilities"]["crisis"].mean()
print("Tech vs Utilities crisis displacement:", round(tech_crisis, 3), round(utilities_crisis, 3))
assert tech_crisis > utilities_crisis, "Utilities should be less volatile than Tech"

stretch_then_rotate_matrix = rotation_matrix @ volatility_stress_matrix
rotate_then_stretch_matrix = volatility_stress_matrix @ rotation_matrix

stretch_then_rotate_points = apply_transformation(standardized_points, stretch_then_rotate_matrix)
rotate_then_stretch_points = apply_transformation(standardized_points, rotate_then_stretch_matrix)

order_difference = np.linalg.norm(stretch_then_rotate_matrix - rotate_then_stretch_matrix)
print("Stretch then rotate:\n", stretch_then_rotate_matrix.round(3))
print("Rotate then stretch:\n", rotate_then_stretch_matrix.round(3))
print("||AB - BA|| =", order_difference.round(3))
print("det of each:", np.linalg.det(stretch_then_rotate_matrix).round(3), np.linalg.det(rotate_then_stretch_matrix).round(3))

assert not np.allclose(stretch_then_rotate_matrix, rotate_then_stretch_matrix)
assert np.isclose(np.linalg.det(stretch_then_rotate_matrix), np.linalg.det(rotate_then_stretch_matrix))
assert not np.allclose(stretch_then_rotate_points,rotate_then_stretch_points)

assert np.allclose(rotation_about_z(0.4) @ rotation_about_z(0.5), rotation_about_z(0.5) @ rotation_about_z(0.4))

uniform_matrix = 0.8 * np.eye(3)
assert np.allclose(uniform_matrix @ rotation_matrix, rotation_matrix @ uniform_matrix)
print("commuting pairs verified")

figure = compare_points_3d(stretch_then_rotate_points, rotate_then_stretch_points, stock_tickers, standardized_axis_names, "Order matters: stretch then rotate (gray) vs rotate then stretch(red)")
figure.write_html("composition_order.html")
print("saved composition_order.html")

crisis_inverse_matrix = np.linalg.inv(crisis_matrix)
calm_inverse_matrix = np.linalg.inv(calm_matrix)
shear_inverse_matrix = np.linalg.inv(return_to_volatility_shear_matrix)
rotation_inverse_matrix = np.linalg.inv(rotation_matrix)

print("Crisis inverse matrix:\n", crisis_inverse_matrix.round(3))
print("Calm inverse matrix:\n", calm_inverse_matrix.round(3))
print("Shear inverse matrix:\n", shear_inverse_matrix.round(3))
print("Rotation inverse matrix:\n", rotation_inverse_matrix.round(3))

inverse_checks = {
    "Crisis": (crisis_matrix, crisis_inverse_matrix, stock_points),
    "Calm": (calm_matrix, calm_inverse_matrix, stock_points),
    "Shear": (return_to_volatility_shear_matrix, shear_inverse_matrix, stock_points),
    "Rotation": (rotation_matrix, rotation_inverse_matrix, stock_points)
}

for name, (matrix, inverse_matrix, original_points) in inverse_checks.items():
    forward_points = apply_transformation(original_points, matrix)
    recovered_points = apply_transformation(forward_points, inverse_matrix)
    print(name,"| recovered Originals:", np.allclose(recovered_points, original_points), "| max error:", np.abs(recovered_points - original_points).max())

identity_matrix = np.eye(3)

for name, (matrix, inverse_matrix, original_points) in inverse_checks.items():
    assert np.allclose(matrix @ inverse_matrix, identity_matrix), name + " A @ A_inv is not one"
    assert np.allclose(inverse_matrix @ matrix, identity_matrix), name + " A_inv @ A is not one"
    assert np.isclose(np.linalg.det(inverse_matrix), 1 / np.linalg.det(matrix)), name + " det(A_inv) != 1/det(A)"

assert np.allclose(rotation_inverse_matrix, rotation_matrix.T), "Rotation inverse should equal transpose"
assert is_orthogonal(rotation_matrix), "Rotation matrix should be orthogonal"

reflection_matrix = reflection_about_plane("xy")
assert np.allclose(reflection_matrix @ reflection_matrix, identity_matrix), "Reflection squared should be identity"

assert np.allclose(np.linalg.inv(stretch_then_rotate_matrix), np.linalg.inv(volatility_stress_matrix) @ rotation_inverse_matrix) #inverse of a compositon reverses the order of the inverses

#Non invertible case : projection onto the xy plane* drops corretation with the market
projection_matrix = projection_onto_plane("xy")
projected_points = apply_transformation(stock_points, projection_matrix)

print("Projection matrix:\n", projection_matrix)
print("det(projection) =", np.linalg.det(projection_matrix))
print("rank(projection) =", np.linalg.matrix_rank(projection_matrix))

#the inverse does not exist
try: 
    np.linalg.inv(projection_matrix)
    print("inverse found (i have no clue why)")
except np.linalg.LinAlgError:
    print("inverse does not exist (as expected)")

#two stocks that differ only in correation but land in the same spot
stock_a = stock_points[0].copy()
stock_b = stock_points[0].copy()
stock_b[2] = stock_a[2] - 0.3

point_a_after = projection_matrix @ stock_a
point_b_after = projection_matrix @ stock_b

print("Stock A before projection:", stock_a.round(3), "after projection:", point_a_after.round(3))
print("Stock B before projection:", stock_b.round(3), "after projection:", point_b_after.round(3))

correlation_axis_vector = np.array([0, 0, 0.1])
print("Projection of the correlation axis vector:", projection_matrix @ correlation_axis_vector)

#Projection Asserts
assert np.isclose(np.linalg.det(projection_matrix), 0)
assert np.linalg.matrix_rank(projection_matrix) == 2
assert not np.allclose(stock_a, stock_b)
assert np.allclose(point_a_after, point_b_after), "Different stocks should collapse to the same point"
assert np.allclose(projection_matrix @ correlation_axis_vector, 0)
assert np.allclose(projection_matrix @ projection_matrix, projection_matrix), "Projecting twice changes nothing"
assert np.allclose(projected_points[:, 2], 0)
assert np.allclose(projected_points[:, :2], stock_points[:, :2])

#Lets un do the standardization
recovered_stock_points = standardized_points * axis_standard_deviation + axis_means 

print ("standardization undone:", np.allclose(recovered_stock_points, stock_points))
print("max error:", np.abs(recovered_stock_points - stock_points).max())

#its not a 3x3 matrix: the origin of the z-space maps to the avg stock not the origine
origin_of_z_space = np.zeros(3)
average_stock = origin_of_z_space * axis_standard_deviation + axis_means
print("Origin of z-space:", np.asarray(average_stock).round(3), "avg stock")

standard_deviation_matrix = np.diag(np.asarray(axis_standard_deviation))
print("Linear part (diagonal of std):\n", standard_deviation_matrix.round(4))

chain_points_in_z_space = apply_transformation(standardized_points, stretch_then_rotate_matrix)
undone_in_z_space = apply_transformation(chain_points_in_z_space, np.linalg.inv(stretch_then_rotate_matrix))
fully_recovered_points = undone_in_z_space * axis_standard_deviation + axis_means

print("full chain recovered real matrics", np.allclose(fully_recovered_points, stock_points))

print("hand check for", first_stock_ticker)
print("z scores:", standardized_points[0].round(3))
print("real values:", recovered_stock_points[0].round(3))
print("original :", stock_points[0].round(3))

#Standardization Asserts
assert np.allclose(recovered_stock_points, stock_points)
assert np.allclose(fully_recovered_points, stock_points)
assert np.allclose(average_stock, axis_means)
assert not np.allclose(average_stock, 0), "A linear map would send the origin to the origin"
assert np.allclose(standardized_points @ standard_deviation_matrix + axis_means, stock_points)
