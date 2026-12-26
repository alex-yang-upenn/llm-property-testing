import numpy as np
from compact_json import Formatter
from pydantic import BaseModel

from .llm.llm_client import RunCost
from .monotonicity_checker.grid_graph import GridShape
from .monotonicity_checker.vertex_cover import minimum_weight_cover_on_grid


class ExhaustiveRunReport(BaseModel):
    grid_shape: GridShape
    vertex_count: int
    run_cost: RunCost
    answer_proportions: dict[str, float]
    weighted_exact_distance: float
    violating_edges_per_axis: list[int]
    violating_edges: list[tuple[list[int], list[int]]]

    def to_json(self) -> str:
        return Formatter(indent_spaces=1, omit_trailing_whitespace=True).serialize(self.model_dump(mode="json"))


def build_exhaustive_run_report(
    grid_shape: GridShape,
    vertex_labels: np.ndarray,
    vertex_weights: np.ndarray,
    answer_proportions: dict[str, float],
    run_cost: RunCost,
) -> ExhaustiveRunReport:
    lower_vertices, upper_vertices, edge_axes = grid_shape.hypergrid_edge_endpoints_and_axes()
    is_violating = (vertex_labels[lower_vertices] == 1) & (vertex_labels[upper_vertices] == 0)
    vertex_coordinates = grid_shape.vertex_coordinates()
    return ExhaustiveRunReport(
        grid_shape=grid_shape,
        vertex_count=grid_shape.vertex_count(),
        run_cost=run_cost,
        answer_proportions=answer_proportions,
        weighted_exact_distance=minimum_weight_cover_on_grid(grid_shape, vertex_labels, vertex_weights)
        / float(vertex_weights[vertex_labels != -1].sum()),
        violating_edges_per_axis=np.bincount(
            edge_axes[is_violating], minlength=len(grid_shape.axis_maxima)
        ).tolist(),
        violating_edges=list(
            zip(
                vertex_coordinates[lower_vertices[is_violating]].tolist(),
                vertex_coordinates[upper_vertices[is_violating]].tolist(),
            )
        ),
    )
