from benchmark_rs_gnn import PAIRS, add_variable_edges
from torch_runner import FeatureGraphNet, run


def model_factory(dim, levels, train_frame):
    model = FeatureGraphNet(dim, "pytorch_gnn", levels)
    model.adjacency.copy_(add_variable_edges(model.adjacency, PAIRS))
    return model


if __name__ == "__main__":
    run("fully_connected_gnn", model_factory=model_factory, metadata={
        "parent_model": "pytorch_gnn",
        "candidate_pairs": len(PAIRS),
        "retained_pairs": len(PAIRS),
        "edge_selection": "all within-month environmental variable pairs",
    })
