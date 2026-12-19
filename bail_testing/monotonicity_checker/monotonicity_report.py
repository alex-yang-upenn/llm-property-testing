import numpy as np
from pydantic import BaseModel

from .grid_graph import GridShape
from .vertex_cover import minimum_weight_cover_on_grid


class MonotonicityReport(BaseModel):
    grid_shape: GridShape
    labeled_vertex_count: int
    violated_cover_edges_per_axis: list[int]
    weighted_exact_distance: float


def build_monotonicity_report(
    grid_shape: GridShape, vertex_labels: np.ndarray, vertex_weights: np.ndarray
) -> MonotonicityReport:
    lower_vertices, upper_vertices, edge_axes = grid_shape.hypergrid_edge_endpoints_and_axes()
    is_violated = (vertex_labels[lower_vertices] == 1) & (vertex_labels[upper_vertices] == 0)
    return MonotonicityReport(
        grid_shape=grid_shape,
        labeled_vertex_count=int(np.sum(vertex_labels != -1)),
        violated_cover_edges_per_axis=np.bincount(
            edge_axes[is_violated], minlength=len(grid_shape.axis_maxima)
        ).tolist(),
        weighted_exact_distance=minimum_weight_cover_on_grid(grid_shape, vertex_labels, vertex_weights)
        / float(vertex_weights[vertex_labels != -1].sum()),
    )
