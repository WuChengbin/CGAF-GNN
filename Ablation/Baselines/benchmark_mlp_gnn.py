import argparse
import copy
import json

import numpy as np
import torch
from torch.utils.data import DataLoader

import benchmark_cgaf_gnn as v4
import common
from torch_runner import FeatureGraphNet, MLP, _frame_arrays, _stream_frame


class GraphOnly(v4.AttentionSpatioTemporalGNN):
    def forward(self, *inputs):
        graph, teacher, attention = super().forward(*inputs)
        return graph, graph, teacher, torch.zeros_like(graph), attention


class StandaloneMLPFusion(v4.UnboundedAdaptiveFusion):
    def forward(self, tabular, values, node_mask, region, depth_id, temporal_context, temporal_available):
        return self.fuse_predictions(
            tabular[:, :-2], region, depth_id, tabular[:, -1], tabular[:, -2], None
        )


def checkpoint_preprocessing(checkpoint):
    train = common.load_split("train", columns=[*common.NEURAL_FEATURES, common.TARGET, "depth_indices"])
    metadata = json.loads(checkpoint.with_name("metrics.json").read_text(encoding="utf-8-sig"))["metadata"]
    if metadata.get("sample_scope") == "cgaf_201404_finite_target":
        train = train.loc[common.cgaf_sample_mask(train)]
    if len(train) != metadata["train_rows"]:
        raise ValueError(f"Training sample count does not match {checkpoint}")
    features = train[common.NEURAL_FEATURES].replace([np.inf, -np.inf], np.nan)
    medians = features.median(numeric_only=True).fillna(0)
    filled = features.fillna(medians).to_numpy(np.float32)
    x_mean, x_std = filled.mean(0), filled.std(0)
    x_std[x_std < 1e-6] = 1.0
    targets = train[common.TARGET].to_numpy(np.float32)
    y_mean, y_std = float(targets.mean()), float(targets.std()) or 1.0
    level_map = {int(level): i for i, level in enumerate(sorted(train.depth_indices.unique()))}
    return medians, x_mean, x_std, y_mean, y_std, level_map


def standalone_predictions(store, device, mlp_checkpoint, gnn_checkpoint):
    """Reconstruct each checkpoint's preprocessing and align predictions to panel rows."""
    if not store.sparse_rows or v4.WINDOW_DIR.resolve() != common.WINDOW_DIR.resolve():
        raise ValueError("Standalone MLP fusion requires the shared sparse OB windows")
    mlp_stats = checkpoint_preprocessing(mlp_checkpoint)
    gnn_stats = checkpoint_preprocessing(gnn_checkpoint)
    mlp = MLP(len(common.NEURAL_FEATURES), len(mlp_stats[-1])).to(device).eval()
    mlp.load_state_dict(torch.load(mlp_checkpoint, map_location="cpu", weights_only=True))
    gnn = FeatureGraphNet(len(common.NEURAL_FEATURES), "pytorch_gnn", len(gnn_stats[-1])).to(device).eval()
    gnn.load_state_dict(torch.load(gnn_checkpoint, map_location="cpu", weights_only=True))
    predictions = np.empty((len(store.raw_o2), 2), np.float32)
    offset = 0
    with torch.inference_mode():
        for split in ("train", "validation", "test"):
            for path in common.files_for_split(split):
                frame = _stream_frame(path)
                if not store.retain_initial_months:
                    frame = frame.loc[frame.year * 100 + frame.month >= 201404]
                rows = slice(offset, offset + len(frame))
                if (not np.all(store.point_split[rows] == split)
                        or not np.array_equal(frame.depth_indices, store.depth_indices[rows])
                        or not np.array_equal(frame.region_id, store.region[rows])
                        or not np.array_equal(frame.year, store.years[rows])
                        or not np.array_equal(frame.month, store.months[rows])
                        or not np.array_equal(frame[common.TARGET].to_numpy(np.float32),
                                              store.raw_o2[rows], equal_nan=True)):
                    raise ValueError(f"Panel rows misaligned with {path}")
                for column, (model, stats) in enumerate(((mlp, mlp_stats), (gnn, gnn_stats))):
                    x, region, depth, _ = _frame_arrays(frame, *stats)
                    y_mean, y_std = stats[3:5]
                    for start in range(0, len(frame), 16384):
                        batch = slice(start, min(start + 16384, len(frame)))
                        inputs = [torch.from_numpy(a[batch]).to(device) for a in (x, region, depth)]
                        physical = model(*inputs).cpu().numpy() * y_std + y_mean
                        predictions[offset + batch.start:offset + batch.stop, column] = (
                            physical - store.target_mean
                        ) / store.target_std
                offset += len(frame)
    if offset != len(predictions) or not np.isfinite(predictions).all():
        raise ValueError("Invalid standalone MLP predictions")
    return torch.from_numpy(predictions)


def run(name, build_graph, *, fusion=False, gnn_name="pytorch_gnn"):
    parser = argparse.ArgumentParser(description=f"Train and evaluate {name}")
    parser.add_argument("--graph-seed", type=int, default=42)
    parser.add_argument("--gnn-epochs", type=int, default=400)
    parser.add_argument("--fusion-epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=60)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if min(args.gnn_epochs, args.fusion_epochs, args.patience) < 1:
        parser.error("epochs and patience must be positive")

    v4.base.set_seed(42)
    store = v4.PanelStore(retain_initial_months=fusion)
    _, reference = v4.base.build_adjacencies()
    adjacency = torch.zeros_like(reference) if fusion else build_graph(reference, store, args.graph_seed)
    model_type = StandaloneMLPFusion if fusion else GraphOnly
    model = model_type(store.tabular_dim, adjacency, len(reference), len(store.depth_values))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = v4.V4_CHECKPOINT
    if fusion:
        checkpoint = common.RESULTS_DIR / "pytorch_mlp" / "best_model.pt"
        gnn_checkpoint = common.RESULTS_DIR / gnn_name / "best_model.pt"
        if not gnn_checkpoint.is_file():
            raise FileNotFoundError(
                f"Missing {gnn_checkpoint}. Run python -u run_all_baselines.py {gnn_name} first."
            )
        branch_predictions = standalone_predictions(store, device, checkpoint, gnn_checkpoint)
        model.tabular = torch.nn.Identity()
    else:
        model.tabular = v4.FullHistoryTabularResNet(store.tabular_dim, store.tabular_feature_indices)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.tabular.load_state_dict({key[8:]: value for key, value in state.items()
                                       if key.startswith("tabular.")})
    model.to(device)
    panel_collator = v4.PanelCollator(store)

    def collator(indices):
        tabular, *rest = panel_collator(indices)
        if fusion:
            tabular = torch.cat((tabular, branch_predictions[indices]), dim=1)
        return tabular, *rest
    loaders = {}
    for split in ("train", "validation", "test"):
        ids = store.split_indices(split)
        if args.smoke:
            ids = ids[:512]
        loaders[split] = DataLoader(v4.IndexDataset(ids), batch_size=v4.BATCH_SIZE,
                                    collate_fn=collator)
    loaders["train_fit"] = DataLoader(loaders["train"].dataset, batch_size=v4.BATCH_SIZE,
                                      shuffle=True, collate_fn=collator)
    stages = [("fusion", args.fusion_epochs)] if fusion else [("gnn", args.gnn_epochs)]
    inactive = {"tabular", "causal_heads", "context_encoder", "output_head",
                "fusion_network", "region_gate_logits", "region_fusion_logits",
                "adaptive_fusion_network", "correction_network", "adaptive_region_logits"}
    for stage, epochs in stages:
        for key, parameter in model.named_parameters():
            parameter.requires_grad_(stage == "gnn" and key.split(".")[0] not in inactive)
        if stage == "fusion":
            for parameter in model.adaptive_fusion_parameters():
                parameter.requires_grad_(True)
        optimizer, scheduler = v4.make_optimizer(model, stage)
        metric_key = "gnn" if stage == "gnn" else "final"
        best_score, stale = float("inf"), 0
        best = copy.deepcopy(model.state_dict())
        for epoch in range(1, (1 if args.smoke else epochs) + 1):
            v4.train_epoch(model, loaders["train_fit"], optimizer, device, stage)
            valid = v4.evaluate(model, loaders["validation"], device, store)[metric_key]
            score = valid["mae"] + .12 * valid["rmse"]
            scheduler.step(score)
            print(f"{stage} {epoch}: validation MAE={valid['mae']:.4f} RMSE={valid['rmse']:.4f}", flush=True)
            if name == "mlp_fully_connected_gnn" and (epoch == 1 or epoch % 5 == 0):
                devices = [torch.cuda.current_device()] if device.type == "cuda" else []
                with torch.random.fork_rng(devices=devices):
                    for split in ("train", "validation", "test"):
                        logged = valid if split == "validation" else v4.evaluate(
                            model, loaders[split], device, store
                        )[metric_key]
                        common.print_metric(f"{stage} [{epoch:03d}/{epochs}] | {split}", logged)
            if score < best_score:
                best_score, stale = score, 0
                best = copy.deepcopy(model.state_dict())
            else:
                stale += 1
                if stale >= args.patience:
                    break
        model.load_state_dict(best)

    output = v4.RESULTS_ROOT / name
    if args.smoke:
        output /= "smoke"
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    for split in ("train", "validation", "test"):
        results[split] = v4.evaluate(model, loaders[split], device, store)
        score = results[split]["final"]
        print(f"{split:>10} | RMSE={score['rmse']:.4f} | MAE={score['mae']:.4f} | R2={score['r2']:.4f}")
    results["metadata"] = {
        "train_rows": len(loaders["train"].dataset), "graph_seed": args.graph_seed,
        "edges_per_biome": adjacency.flatten(1).count_nonzero(dim=1).tolist(),
        "smoke": args.smoke, "mlp_checkpoint": str(checkpoint),
    }
    if fusion:
        results["metadata"]["gnn_checkpoint"] = str(gnn_checkpoint)
        results["metadata"].pop("edges_per_biome")
    (output / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    torch.save(model.state_dict(), output / "best_model.pt")

