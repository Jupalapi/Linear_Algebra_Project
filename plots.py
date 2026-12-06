import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

def plot_points_3d(points, tickers, sector_of_ticker, axis_lables, title):
    points_table = pd.DataFrame(points, columns=axis_lables, index=tickers)
    points_table["sector"] = points_table.index.map(sector_of_ticker)
    figure = px.scatter_3d(points_table, x=axis_lables[0], y=axis_lables[1], z=axis_lables[2], color="sector", text=points_table.index, title=title)
    figure.update_traces(marker_size=4)
    return figure


def compare_points_3d(original_points, transformed_points, tickers, axis_lables, title):
    figure = go.Figure()

    figure.add_trace(go.Scatter3d(x=original_points[:, 0], y=original_points[:, 1], z=original_points[:, 2], mode="markers", marker=dict(size=4, color="gray"), text=tickers, name="Original"))
    figure.add_trace(go.Scatter3d(x=transformed_points[:, 0], y=transformed_points[:, 1], z=transformed_points[:, 2], mode="markers", marker=dict(size=4, color="crimson"), text=tickers, name="Transformed"))

    line_x, line_y, line_z = [], [], []
    for original, transformed in zip(original_points, transformed_points):
        line_x += [original[0], transformed[0], None]
        line_y += [original[1], transformed[1], None]
        line_z += [original[2], transformed[2], None]
    figure.add_trace(go.Scatter3d(x=line_x, y=line_y, z=line_z, mode="lines", line=dict(color="lightgray", width=1), showlegend=False))
    figure.update_layout(title=title, scene=dict(xaxis_title=axis_lables[0],yaxis_title=axis_lables[1],zaxis_title=axis_lables[2]))
    return figure

