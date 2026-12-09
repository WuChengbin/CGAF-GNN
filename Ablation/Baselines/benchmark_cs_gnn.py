import numpy as np

import common
from benchmark_rs_gnn import PAIRS, PAIR_COUNT, add_variable_edges
from torch_runner import FeatureGraphNet, run


def select_pairs(train):
    columns = [f"{name}_t" for name in common.VARIABLES]
    values = train[columns].replace([np.inf, -np.inf], np.nan)
    masks = train[[f"{name}_mask" for name in columns]].to_numpy() == 1
    corr = values.where(masks).corr(min_periods=30).to_numpy()
    scores = np.abs(corr[PAIRS[:, 0], PAIRS[:, 1]])
    valid = np.flatnonzero(np.isfinite(scores))
    if len(valid) < PAIR_COUNT:
        raise ValueError(f"Only {len(valid)} valid pairs for the {PAIR_COUNT}-pair budget")
    order = valid[np.argsort(-scores[valid], kind="stable")]
    return PAIRS[order[:PAIR_COUNT]]


def model_factory(dim, levels, train_frame):
    model = FeatureGraphNet(dim, "pytorch_gnn", levels)
    model.adjacency.copy_(add_variable_edges(model.adjacency, select_pairs(train_frame)))
    return model


if __name__ == "__main__":
    run("correlation_gnn", model_factory=model_factory, metadata={
        "parent_model": "pytorch_gnn",
        "candidate_pairs": len(PAIRS), "retained_pairs": PAIR_COUNT,
        "edge_selection": "training-only absolute Pearson correlation, current-month variables",
    })
