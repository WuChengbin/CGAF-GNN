import numpy as np
import torch

import common
from torch_runner import FeatureGraphNet, run


KEEP_FRACTION = 0.70
VARIABLE_COUNT = len(common.VARIABLES)
PAIRS = np.column_stack(np.triu_indices(VARIABLE_COUNT, k=1))
PAIR_COUNT = round(KEEP_FRACTION * len(PAIRS))


def add_variable_edges(adjacency, pairs):

    graph = adjacency / adjacency.diagonal(dim1=-2, dim2=-1).unsqueeze(-1)
    left, right = pairs.T
    offsets = (0, VARIABLE_COUNT + 1, 2 * VARIABLE_COUNT + 1, 3 * VARIABLE_COUNT + 1)
    for offset in offsets:
        graph[:, left + offset, right + offset] = 1
        graph[:, right + offset, left + offset] = 1
    print(f"Cross-variable pairs per month: {len(PAIRS)} candidates, {len(pairs)} retained", flush=True)
    return graph / graph.abs().sum(dim=-1, keepdim=True)


def model_factory(dim, levels, train_frame):
    model = FeatureGraphNet(dim, "pytorch_gnn", levels)
    selected = np.random.default_rng(42).choice(len(PAIRS), PAIR_COUNT, replace=False)
    model.adjacency.copy_(add_variable_edges(model.adjacency, PAIRS[selected]))
    return model


if __name__ == "__main__":
    run("random_sparse_gnn", model_factory=model_factory, metadata={
        "parent_model": "pytorch_gnn", "graph_seed": 42,
        "candidate_pairs": len(PAIRS), "retained_pairs": PAIR_COUNT,
        "edge_selection": "uniform random cross-variable pairs",
    })
