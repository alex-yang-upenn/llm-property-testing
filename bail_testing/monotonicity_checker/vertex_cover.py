import networkx as nx
import numpy as np

from .grid_graph import GridShape


def minimum_weight_cover_on_grid(grid_shape: GridShape, vertex_labels: np.ndarray, vertex_weights: np.ndarray) -> float:
    flow_network = nx.DiGraph()
    lower_vertices, upper_vertices, _ = grid_shape.hypergrid_edge_endpoints_and_axes()
    flow_network.add_edges_from(zip(lower_vertices.tolist(), upper_vertices.tolist()))
    flow_network.add_edges_from(
        ("source", int(vertex), {"capacity": float(vertex_weights[vertex])})
        for vertex in np.flatnonzero(vertex_labels == 1)
    )
    flow_network.add_edges_from(
        (int(vertex), "sink", {"capacity": float(vertex_weights[vertex])})
        for vertex in np.flatnonzero(vertex_labels == 0)
    )
    if "source" not in flow_network or "sink" not in flow_network:
        return 0.0
    return nx.minimum_cut_value(flow_network, "source", "sink")
