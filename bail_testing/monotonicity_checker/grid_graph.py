import numpy as np
from pydantic import BaseModel


class GridShape(BaseModel, frozen=True):
    axis_maxima: list[int]

    def vertex_count(self) -> int:
        return int(np.prod([maximum + 1 for maximum in self.axis_maxima]))

    def vertex_coordinates(self) -> np.ndarray:
        """Returns an array of shape (n, d) where each entry is the d-dimensional hypergrid coordinates of a vertex."""
        axis_lengths = [maximum + 1 for maximum in self.axis_maxima]
        return np.indices(axis_lengths).reshape(len(axis_lengths), -1).T

    def hypergrid_edge_endpoints_and_axes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        vertex_grid = np.arange(self.vertex_count()).reshape([maximum + 1 for maximum in self.axis_maxima])
        lower_vertices, upper_vertices, edge_axes = [], [], []
        for axis_index in range(len(self.axis_maxima)):
            lower_on_axis = np.delete(vertex_grid, -1, axis=axis_index).ravel()
            lower_vertices.append(lower_on_axis)
            upper_vertices.append(np.delete(vertex_grid, 0, axis=axis_index).ravel())
            edge_axes.append(np.full(lower_on_axis.size, axis_index))
        return np.concatenate(lower_vertices), np.concatenate(upper_vertices), np.concatenate(edge_axes)
