import copy
import random
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import common


BATCH_SIZE = 16384
EPOCHS = 200
PATIENCE = 25


class CategoricalContext(nn.Module):
    def __init__(self, levels):
        super().__init__()
        self.region_embedding = nn.Embedding(5, 8)
        self.depth_embedding = nn.Embedding(levels, 12)

    def forward(self, x, region, depth):
        return torch.cat([x, self.region_embedding(region), self.depth_embedding(depth)], dim=1)


class MLP(nn.Module):
    def __init__(self, dim, levels):
        super().__init__()
        self.context = CategoricalContext(levels)
        self.net = nn.Sequential(nn.Linear(dim + 20, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(.12),
                                 nn.Linear(256, 128), nn.GELU(), nn.Dropout(.08), nn.Linear(128, 1))
    def forward(self, x, region, depth):
        return self.net(self.context(x, region, depth)).squeeze(1)


class ResidualBlock(nn.Module):
    def __init__(self, width, dropout=.10):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(width, width))
    def forward(self, x):
        return x + self.net(x)


class ResNet(nn.Module):
    def __init__(self, dim, levels):
        super().__init__()
        self.context = CategoricalContext(levels)
        self.input = nn.Sequential(nn.Linear(dim + 20, 256), nn.GELU())
        self.blocks = nn.Sequential(ResidualBlock(256, .12), ResidualBlock(256, .10),
                                    ResidualBlock(256, .08))
        self.head = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1))
    def forward(self, x, region, depth):
        x = self.context(x, region, depth)
        return self.head(self.blocks(self.input(x))).squeeze(1)


class FeatureGraphNet(nn.Module):
    """GNN over 23 variables at t,t-1,t-2,t-3 plus an O2 query node."""
    def __init__(self, dim, mode, levels):
        super().__init__()
        self.mode = mode
        self.value_start = len(common.NEURAL_META_FEATURES)
        self.mask_start = self.value_start + len(common.VALUE_FEATURES)
        hidden = 48
        self.scale = nn.Parameter(torch.randn(23, hidden) * .03)
        self.variable_embedding = nn.Embedding(24, hidden)
        self.lag_embedding = nn.Embedding(4, hidden)
        self.query = nn.Parameter(torch.randn(hidden) * .03)
        self.messages = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden * 2, hidden), nn.GELU(), nn.Linear(hidden, hidden))
            for _ in range(3)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(3)])
        self.tabular = ResNet(dim, levels)
        self.graph_head = nn.Sequential(nn.Linear(hidden * 2 + 28, 128), nn.GELU(),
                                        ResidualBlock(128, .08), nn.Linear(128, 1))
        self.region_embedding = nn.Embedding(5, 16)
        self.depth_embedding = nn.Embedding(levels, 12)
        self.fusion_logits = nn.Parameter(torch.zeros(5))
        self.adaptive_fusion = nn.Sequential(
            nn.LayerNorm(1 + 1 + 1 + 2 + 16 + 12),
            nn.Linear(33, 32), nn.GELU(), nn.Linear(32, 1),
        )
        adjacency = self._adjacency(mode)
        self.register_buffer("adjacency", adjacency)

    @staticmethod
    def _adjacency(mode):
        import causal_graph_base as causal_base
        temporal, causal = causal_base.build_adjacencies()
        if mode == "pytorch_gnn":
            adjacency = temporal + torch.eye(temporal.shape[-1]).unsqueeze(0)
        else:
            adjacency = temporal + causal + torch.eye(temporal.shape[-1]).unsqueeze(0)
        degree = adjacency.abs().sum(2, keepdim=True).clamp_min(1.0)
        return adjacency / degree

    def forward(self, x, region, depth):
        batch = len(x)
        values = x[:, self.value_start:self.mask_start].reshape(batch, 4, 23)
        masks = x[:, self.mask_start:self.mask_start + len(common.MASK_FEATURES)].reshape(batch, 4, 23)
        variable_ids = torch.arange(23, device=x.device)
        lag_ids = torch.arange(4, device=x.device)
        nodes = (values.unsqueeze(-1) * self.scale[None, None]
                 + self.variable_embedding(variable_ids)[None, None]
                 + self.lag_embedding(lag_ids)[None, :, None])
        nodes = nodes * masks.unsqueeze(-1)
        query = self.query.expand(batch, 1, -1)
        nodes = torch.cat([nodes[:, 0], query, nodes[:, 1:].reshape(batch, 69, -1)], dim=1)
        node_mask = torch.cat([masks[:, 0], torch.ones(batch, 1, device=x.device),
                               masks[:, 1:].reshape(batch, 69)], dim=1).unsqueeze(-1)
        adjacency = self.adjacency[region]
        for message, norm in zip(self.messages, self.norms):
            aggregate = torch.bmm(adjacency, nodes)
            nodes = norm(nodes + message(torch.cat([nodes, aggregate], dim=2))) * node_mask
        pooled = (nodes * node_mask).sum(1) / node_mask.sum(1).clamp_min(1.0)
        graph = self.graph_head(torch.cat([
            nodes[:, 23], pooled, self.region_embedding(region), self.depth_embedding(depth),
        ], dim=1)).squeeze(1)
        if self.mode == "pytorch_gnn":
            return graph
        tabular = self.tabular(x, region, depth)
        if self.mode == "pytorch_causal_regularized_gnn":
            return graph + .20 * tabular


        if self.mode == "adaptive_fusion_panel":
            month = x[:, :len(common.NEURAL_META_FEATURES)]
            month_features = month[:, -2:] if month.shape[1] >= 2 else torch.zeros(
                batch, 2, device=x.device
            )
            fusion_features = torch.cat([
                graph.unsqueeze(1), tabular.unsqueeze(1),
                (tabular - graph).unsqueeze(1), month_features,
                self.region_embedding(region), self.depth_embedding(depth),
            ], dim=1)
            adjustment = 0.75 * torch.tanh(
                self.adaptive_fusion(fusion_features).squeeze(1)
            )
            share = torch.sigmoid(self.fusion_logits[region] + adjustment)
        else:
            share = torch.sigmoid(self.fusion_logits[region])
        return (1.0 - share) * graph + share * tabular


@torch.no_grad()
def predict(model, loader, device, y_mean, y_std):
    model.eval()
    truth, output = [], []
    for x, region, depth, y in loader:
        prediction = model(x.to(device), region.to(device), depth.to(device))
        truth.append(y.numpy())
        output.append(prediction.cpu().numpy())
    return np.concatenate(truth) * y_std + y_mean, np.concatenate(output) * y_std + y_mean


def _stream_frame(path):
    columns = list(dict.fromkeys([*common.NEURAL_FEATURES, *common.MASK_FEATURES,
                                  *common.O2_FEATURES, common.TARGET,
                                  "region_id", "depth_indices"]))
    return (pd.read_parquet(path, columns=columns) if path.suffix == ".parquet"
            else pd.read_csv(path, usecols=columns, low_memory=False))


def _stream_files(split):
    return common.files_for_split(split)


def _frame_arrays(frame, medians, x_mean, x_std, y_mean, y_std, level_map):
    x = frame[common.NEURAL_FEATURES].replace([np.inf, -np.inf], np.nan)
    x = x.fillna(medians).to_numpy(np.float32)
    x = ((x - x_mean) / x_std).astype(np.float32)
    mask_start = len(common.NEURAL_META_FEATURES) + len(common.VALUE_FEATURES)
    mask_end = mask_start + len(common.MASK_FEATURES)
    x[:, mask_start:mask_end] = frame[common.MASK_FEATURES].fillna(0).to_numpy(np.float32)
    region = frame["region_id"].to_numpy(np.int64)
    depth = frame["depth_indices"].map(level_map).to_numpy(np.int64)
    y = ((frame[common.TARGET].to_numpy(np.float32) - y_mean) / y_std).astype(np.float32)
    return x, region, depth, y


@torch.no_grad()
def _stream_evaluate(model, split, device, medians, x_mean, x_std, y_mean, y_std, level_map):
    model.eval()
    count = 0
    abs_error = sq_error = sum_y = sum_y2 = 0.0
    for path in _stream_files(split):
        frame = _stream_frame(path)
        x, region, depth, y = _frame_arrays(frame, medians, x_mean, x_std, y_mean, y_std, level_map)
        for start in range(0, len(y), BATCH_SIZE * 2):
            stop = min(start + BATCH_SIZE * 2, len(y))
            prediction = model(
                torch.from_numpy(x[start:stop]).to(device),
                torch.from_numpy(region[start:stop]).to(device),
                torch.from_numpy(depth[start:stop]).to(device),
            ).cpu().numpy()
            actual = y[start:stop] * y_std + y_mean
            predicted = prediction * y_std + y_mean
            error = predicted - actual
            count += len(error); abs_error += float(np.abs(error).sum())
            sq_error += float(np.square(error).sum())
            sum_y += float(actual.sum()); sum_y2 += float(np.square(actual).sum())
        del frame, x, region, depth, y
    mse = sq_error / max(count, 1)
    variance = sum_y2 - sum_y * sum_y / max(count, 1)
    return {
        "mae": abs_error / max(count, 1),
        "rmse": float(np.sqrt(mse)),
        "r2": float(1.0 - sq_error / max(variance, 1e-12)),
    }


def run(name, model_factory=None, metadata=None):
    random.seed(common.SEED); np.random.seed(common.SEED); torch.manual_seed(common.SEED)
    frames = common.load_all()
    def neural_xy(frame, medians=None):
        x = frame[common.NEURAL_FEATURES].replace([np.inf, -np.inf], np.nan)
        if medians is None:
            medians = x.median(numeric_only=True).fillna(0.0)
        return x.fillna(medians).to_numpy(np.float32), frame[common.TARGET].to_numpy(np.float32), medians
    x_train, y_train, medians = neural_xy(frames["train"])
    x_valid, y_valid, _ = neural_xy(frames["validation"], medians)
    x_test, y_test, _ = neural_xy(frames["test"], medians)
    x_mean, x_std = x_train.mean(0), x_train.std(0); x_std[x_std < 1e-6] = 1.0
    x_train = ((x_train-x_mean)/x_std).astype(np.float32)
    x_valid = ((x_valid-x_mean)/x_std).astype(np.float32)
    x_test = ((x_test-x_mean)/x_std).astype(np.float32)
    mask_start = len(common.NEURAL_META_FEATURES) + len(common.VALUE_FEATURES)
    mask_end = mask_start + len(common.MASK_FEATURES)
    for array, frame in ((x_train,frames["train"]),(x_valid,frames["validation"]),(x_test,frames["test"])):
        array[:, mask_start:mask_end] = frame[common.MASK_FEATURES].fillna(0).to_numpy(np.float32)
    y_mean, y_std = float(y_train.mean()), float(y_train.std()) or 1.0
    y_scaled = ((y_train-y_mean)/y_std).astype(np.float32)
    levels = np.sort(frames["train"]["depth_indices"].unique()); level_map={int(v):i for i,v in enumerate(levels)}
    regions={k:frames[k]["region_id"].to_numpy(np.int64) for k in frames}
    depths={k:frames[k]["depth_indices"].map(level_map).to_numpy(np.int64) for k in frames}
    loaders={}
    for split,x,y in (("train",x_train,y_scaled),("validation",x_valid,(y_valid-y_mean)/y_std),("test",x_test,(y_test-y_mean)/y_std)):
        ds=TensorDataset(torch.from_numpy(x),torch.from_numpy(regions[split]),torch.from_numpy(depths[split]),torch.from_numpy(np.asarray(y,np.float32)))
        loaders[split]=DataLoader(ds,batch_size=BATCH_SIZE*(1 if split=="train" else 2),shuffle=split=="train",pin_memory=True)
    model_dim = len(common.NEURAL_FEATURES)
    if model_factory is not None:
        model = model_factory(model_dim, len(levels), frames["train"])
    elif name == "pytorch_mlp":
        model = MLP(model_dim, len(levels))
    elif name == "pytorch_tabular_resnet":
        model = ResNet(model_dim, len(levels))
    else:
        model = FeatureGraphNet(model_dim, name, len(levels))
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu"); model.to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=4e-4,weight_decay=2e-4)
    best_state,best_score,stale=copy.deepcopy(model.state_dict()),float("inf"),0
    for epoch in range(1,EPOCHS+1):
        model.train()
        for x,region,depth,y in loaders["train"]:
            x,region,depth,y=x.to(device),region.to(device),depth.to(device),y.to(device); optimizer.zero_grad(set_to_none=True)
            error=model(x,region,depth)-y; loss=.35*error.abs().mean()+.65*error.square().mean(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),3.0); optimizer.step()
        actual,pred=predict(model,loaders["validation"],device,y_mean,y_std); value=common.metric(actual,pred); score=value["mae"]+.12*value["rmse"]
        if score<best_score: best_score,stale,best_state=score,0,copy.deepcopy(model.state_dict())
        else: stale+=1
        if epoch == 1 or epoch % 5 == 0:
            splits = ("train", "validation", "test") if name in {
                "pytorch_mlp", "fully_connected_gnn", "random_sparse_gnn", "correlation_gnn",
            } else ("validation",)
            for split in splits:
                logged = value
                if split != "validation":
                    devices = [torch.cuda.current_device()] if device.type == "cuda" else []
                    with torch.random.fork_rng(devices=devices):
                        actual, pred = predict(model, loaders[split], device, y_mean, y_std)
                    logged = common.metric(actual, pred)
                print(f"Epoch [{epoch:03d}/{EPOCHS}]", end=" | ", flush=True)
                common.print_metric(split, logged)
        if stale>=PATIENCE: print(f"Early stopping at epoch {epoch}",flush=True); break
    model.load_state_dict(best_state); metrics={}
    for split in ("train","validation","test"):
        actual,pred=predict(model,loaders[split],device,y_mean,y_std); metrics[split]=common.metric(actual,pred); common.print_metric(split,metrics[split])
    directory=common.RESULTS_DIR/name; directory.mkdir(parents=True,exist_ok=True); torch.save(model.state_dict(),directory/"best_model.pt")
    common.save_result(name,metrics,{"device":str(device),"train_rows":len(y_train),"depth_levels":levels.tolist(),"categorical_embeddings":{"region_id":8,"depth_indices":12}, **(metadata or {})})
    return

