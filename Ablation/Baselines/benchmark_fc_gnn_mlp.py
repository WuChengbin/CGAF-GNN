from benchmark_mlp_gnn import run


if __name__ == "__main__":
    run("mlp_fully_connected_gnn", None, fusion=True, gnn_name="fully_connected_gnn")
