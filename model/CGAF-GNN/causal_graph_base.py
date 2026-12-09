import copy
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
PROJECT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT / "Dataset" / "Dataset_29l_ob"

GRAPH_PATH = PROJECT / "regional_causal_graph.json"
RESULT_DIR = (
    Path(__file__).resolve().parents[1]
    / "Results" 
)
TABULAR_CHECKPOINT = (
    Path(__file__).resolve().parent
    / "Results"
)
SPATIAL_FEATURES = [
    "longitude", "latitude", "lon_sin", "lon_cos", "lat_sin", "lat_cos",
]
SPATIAL_HIDDEN = 16
TARGET = "o2"
REGION = "region_id"
SEED = 42
MAX_LAG = 3

VARIABLES = [
    "thetao_mean", "so_mean", "uo_mean", "vo_mean", "zos_mean",
    "mlotst_mean", "siconc_mean", "sithick_mean", "fgco2", "talk",
    "tco2", "chl", "fe", "no3", "nppv", "ph", "phyc", "po4",
    "si", "spco2", "eastward_wind", "northward_wind", "wind_speed",
]
CURRENT_FEATURES = [
    "longitude", "latitude", *VARIABLES, "month",
    "month_sin", "month_cos", "lon_sin", "lon_cos", "lat_sin", "lat_cos",
]
GROUP_COLUMNS = ["longitude", "latitude", "depth_indices", "year"]
NODE_COUNT = len(VARIABLES) + 1 + MAX_LAG * len(VARIABLES)
O2_NODE = len(VARIABLES)

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def node_index(name, lag):
    if lag == 0 and name == TARGET:
        return O2_NODE
    variable_id = VARIABLES.index(name)
    if lag == 0:
        return variable_id
    return len(VARIABLES) + 1 + (lag - 1) * len(VARIABLES) + variable_id


def build_adjacencies():
    """Return separate temporal and signed PCMCI adjacency matrices."""
    specification = json.loads(GRAPH_PATH.read_text(encoding="utf-8"))
    num_regions = len(specification["regions"])
    temporal = torch.zeros(num_regions, NODE_COUNT, NODE_COUNT)
    causal = torch.zeros_like(temporal)

    for region_key, region in specification["regions"].items():
        region_id = int(region_key)
        for lag in range(1, MAX_LAG + 1):
            for variable in VARIABLES:
                source = node_index(variable, lag)
                target = node_index(variable, lag - 1)
                temporal[region_id, target, source] = 1.0
        for edge in region["edges"]:


            if isinstance(edge, (list, tuple)):
                source_name, target_name, sign_name = edge[:3]
                source_lag, target_lag = 1, 0
                strength, confidence_name = 0.0, "fallback"
            else:
                source_name, target_name = edge["source"], edge["target"]
                source_lag = int(edge.get("source_lag", 1))
                target_lag = int(edge.get("target_lag", 0))
                sign_name = edge.get("sign", "+")
                strength = abs(float(edge.get("strength", 0.0)))
                confidence_name = edge.get("confidence", "fallback")
            source = node_index(source_name, source_lag)
            target = node_index(target_name, target_lag)
            sign = 1.0 if sign_name == "+" else -1.0
            confidence = {
                "high": 1.0, "provisional": 0.55, "fallback": 0.30
            }.get(confidence_name, 0.40)

            causal[region_id, target, source] = (
                sign * confidence * (0.5 + min(strength * 4.0, 1.0))
            )
    return temporal, causal


class O2Dataset(Dataset):
    def __init__(
        self, frame, variable_mean, variable_std, tab_mean, tab_std,
        target_mean, target_std,
    ):
        frame = frame.sort_values(
            GROUP_COLUMNS + ["month"]
        ).reset_index(drop=True)
        current = (
            frame[VARIABLES].to_numpy(np.float32) - variable_mean
        ) / variable_std
        current_frame = pd.DataFrame(current, columns=VARIABLES)
        group_keys = [frame[column] for column in GROUP_COLUMNS]
        values = [current]
        for lag in range(1, MAX_LAG + 1):
            values.append(
                current_frame.groupby(group_keys, sort=False).shift(lag)
                .fillna(0.0).to_numpy(np.float32)
            )
        history = np.minimum(
            frame["month"].to_numpy(np.int64) - 1, MAX_LAG
        )
        current_tabular = (
            frame[CURRENT_FEATURES].to_numpy(np.float32) - tab_mean
        ) / tab_std
        available = np.stack(
            [(history >= lag).astype(np.float32)
             for lag in range(1, MAX_LAG + 1)],
            axis=1,
        )
        self.tabular = np.concatenate(
            [current_tabular, *values[1:], available], axis=1
        ).astype(np.float32)
        self.nodes = np.zeros((len(frame), NODE_COUNT), dtype=np.float32)
        self.nodes[:, :len(VARIABLES)] = values[0]
        start = len(VARIABLES) + 1
        for lag in range(1, MAX_LAG + 1):
            self.nodes[:, start:start + len(VARIABLES)] = values[lag]
            start += len(VARIABLES)
        self.node_mask = np.zeros_like(self.nodes)
        self.node_mask[:, :len(VARIABLES) + 1] = 1.0
        start = len(VARIABLES) + 1
        for lag in range(1, MAX_LAG + 1):
            self.node_mask[
                :, start:start + len(VARIABLES)
            ] = (history >= lag)[:, None]
            start += len(VARIABLES)
        self.region = frame[REGION].to_numpy(np.int64)
        self.target = (
            frame[TARGET].to_numpy(np.float32) - target_mean
        ) / target_std

    def __len__(self):
        return len(self.target)

    def __getitem__(self, index):
        return (
            torch.from_numpy(self.tabular[index]),
            torch.from_numpy(self.nodes[index]),
            torch.from_numpy(self.node_mask[index]),
            torch.tensor(self.region[index], dtype=torch.long),
            torch.tensor(self.target[index], dtype=torch.float32),
        )



def metric(actual, predicted):
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
    }



def text(name, result):
    return (
        f"{name} MAE={result['mae']:.4f} "
        f"RMSE={result['rmse']:.4f} R2={result['r2']:.4f}"
    )


BATCH_SIZE = 512
PRETRAIN_EPOCHS = 500
CAUSAL_EPOCHS = 500
FINETUNE_EPOCHS = 500
PATIENCE = 100
HIDDEN = 48


if REGION not in CURRENT_FEATURES:
    month_index = CURRENT_FEATURES.index("month")
    CURRENT_FEATURES.insert(month_index + 1, REGION)


class CausalPropagation(nn.Module):
    """Signed message passing without a raw-node readout bypass."""

    def __init__(self, hidden, layers=3, dropout=0.12):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden * 3, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, hidden),
            )
            for _ in range(layers)
        ])
        self.norms = nn.ModuleList([
            nn.LayerNorm(hidden) for _ in range(layers)
        ])
        self.layer_gates = nn.Parameter(
            torch.tensor([-0.5, -1.0, -1.5])
        )

    def forward(self, nodes, positive, negative, mask):

        identity = torch.eye(
            nodes.size(1), device=nodes.device, dtype=nodes.dtype
        ).expand(nodes.size(0), -1, -1)
        positive = positive + identity
        negative_degree = negative.sum(dim=-1, keepdim=True).clamp_min(1.0)
        positive_degree = positive.sum(dim=-1, keepdim=True).clamp_min(1.0)
        for layer, norm, gate in zip(
            self.layers, self.norms, self.layer_gates
        ):
            positive_message = torch.bmm(positive, nodes) / positive_degree
            negative_message = torch.bmm(negative, nodes) / negative_degree
            update = layer(torch.cat([
                nodes, positive_message, negative_message
            ], dim=-1))
            nodes = norm(
                nodes + torch.sigmoid(gate) * update
            ) * mask
        return nodes


class TabularResidualBlock(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(width, width),
            nn.BatchNorm1d(width),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.BatchNorm1d(width),
        )

    def forward(self, x):
        return torch.relu(x + self.block(x))


class TabularBackbone(nn.Module):
    def __init__(self, input_dim, width=256):
        super().__init__()
        self.input = nn.Sequential(
            nn.Linear(input_dim, width), nn.BatchNorm1d(width), nn.ReLU()
        )
        self.blocks = nn.Sequential(
            TabularResidualBlock(width, 0.15),
            TabularResidualBlock(width, 0.15),
            TabularResidualBlock(width, 0.10),
        )
        self.head = nn.Sequential(
            nn.Linear(width, 64), nn.ReLU(), nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.head(self.blocks(self.input(x))).squeeze(-1)

class DualChannelCausalGNN(nn.Module):
    def __init__(self, tabular_dim, causal_adjacency, num_regions):
        super().__init__()
        self.tabular_dim = tabular_dim
        self.register_buffer(
            "positive_adjacency", causal_adjacency.clamp_min(0)
        )
        self.register_buffer(
            "negative_adjacency", (-causal_adjacency).clamp_min(0)
        )
        self.node_scale = nn.Embedding(
            len(VARIABLES) + 1, HIDDEN
        )
        self.node_bias = nn.Embedding(
            len(VARIABLES) + 1, HIDDEN
        )
        self.lag_embedding = nn.Embedding(MAX_LAG + 1, HIDDEN)
        self.o2_query = nn.Parameter(torch.zeros(1, HIDDEN))
        self.register_buffer("node_types", torch.cat([
            torch.arange(len(VARIABLES) + 1),
            *[
                torch.arange(len(VARIABLES))
                for _ in range(MAX_LAG)
            ],
        ]))
        self.register_buffer("lag_ids", torch.cat([
            torch.zeros(len(VARIABLES) + 1, dtype=torch.long),
            *[
                torch.full(
                    (len(VARIABLES),), lag, dtype=torch.long
                )
                for lag in range(1, MAX_LAG + 1)
            ],
        ]))
        nn.init.normal_(self.node_scale.weight, std=0.08)
        nn.init.normal_(self.node_bias.weight, std=0.02)
        nn.init.normal_(self.lag_embedding.weight, std=0.02)
        nn.init.normal_(self.o2_query, std=0.02)

        self.causal_encoder = CausalPropagation(HIDDEN)
        self.region_embedding = nn.Embedding(num_regions, 12)
        self.spatial_indices = [
            CURRENT_FEATURES.index(name) for name in SPATIAL_FEATURES
        ]
        self.spatial_encoder = nn.Sequential(
            nn.Linear(len(SPATIAL_FEATURES), 32),
            nn.GELU(),
            nn.Dropout(0.08),
            nn.Linear(32, SPATIAL_HIDDEN),
            nn.LayerNorm(SPATIAL_HIDDEN),
        )
        self.causal_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(HIDDEN + 12 + SPATIAL_HIDDEN, 64),
                nn.GELU(),
                nn.Dropout(0.12),
                nn.Linear(64, 1),
            )
            for _ in range(num_regions)
        ])


        for head in self.causal_heads:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)


        self.region_gate_logits = nn.Parameter(
            torch.full((num_regions,), -1.4)
        )

        torch.manual_seed(SEED)
        self.tabular = TabularBackbone(tabular_dim)

    def causal_parameters(self):
        excluded = {id(parameter) for parameter in self.tabular.parameters()}
        return [
            parameter for parameter in self.parameters()
            if id(parameter) not in excluded
        ]

    def causal_gate(self, region):
        return 0.05 + 0.45 * torch.sigmoid(
            self.region_gate_logits[region]
        )

    def forward(
        self, tabular, values, node_mask, region, use_causal=True,
    ):
        tabular_prediction = self.tabular(
            tabular[:, :self.tabular_dim]
        )
        if not use_causal:
            return tabular_prediction, tabular_prediction, torch.zeros_like(
                tabular_prediction
            )
        nodes = (
            values.unsqueeze(-1) * self.node_scale(self.node_types)
            + self.node_bias(self.node_types)
            + self.lag_embedding(self.lag_ids)
        )
        mask = node_mask.unsqueeze(-1)
        nodes = nodes * mask
        nodes[:, O2_NODE] = self.o2_query
        positive = self.positive_adjacency[region]
        negative = self.negative_adjacency[region]
        encoded = self.causal_encoder(nodes, positive, negative, mask)
        spatial_features = self.spatial_encoder(
            tabular[:, self.spatial_indices]
        )
        causal_features = torch.cat([
            encoded[:, O2_NODE],
            self.region_embedding(region),
            spatial_features,
        ], dim=-1)
        causal_residual = torch.empty_like(tabular_prediction)
        for region_id, head in enumerate(self.causal_heads):
            selected = region == region_id
            if selected.any():
                causal_residual[selected] = head(
                    causal_features[selected]
                ).squeeze(-1)
        correction = self.causal_gate(region) * causal_residual
        return (
            tabular_prediction + correction,
            tabular_prediction,
            correction,
        )


@torch.no_grad()
def evaluate(model, loader, device, y_mean, y_std, use_causal=True):
    model.eval()
    actual, predicted, tabular_values, regions, corrections = [], [], [], [], []
    for tabular, nodes, mask, region, target in loader:
        tabular, nodes, mask = (
            tabular.to(device), nodes.to(device), mask.to(device)
        )
        output, baseline, correction = model(
            tabular, nodes, mask, region.to(device),
            use_causal=use_causal,
        )
        actual.append(target.numpy())
        predicted.append(output.cpu().numpy())
        tabular_values.append(baseline.cpu().numpy())
        regions.append(region.numpy())
        corrections.append(correction.cpu().numpy())
    actual = np.concatenate(actual) * y_std + y_mean
    predicted = np.concatenate(predicted) * y_std + y_mean
    tabular_values = np.concatenate(tabular_values) * y_std + y_mean
    regions = np.concatenate(regions)
    corrections = np.concatenate(corrections) * y_std
    overall = metric(actual, predicted)
    baseline = metric(actual, tabular_values)
    by_region = {
        int(value): metric(
            actual[regions == value], predicted[regions == value]
        )
        for value in np.unique(regions)
    }
    return overall, baseline, by_region, float(np.mean(np.abs(corrections)))


def run_epoch(
    model, loader, optimizer, device, mode, mse, smooth,
):
    model.train()
    if mode == "causal":

        model.tabular.eval()
    for tabular, nodes, mask, region, target in loader:
        tabular, nodes, mask = (
            tabular.to(device), nodes.to(device), mask.to(device)
        )
        region, target = region.to(device), target.to(device)
        optimizer.zero_grad(set_to_none=True)
        output, baseline, correction = model(
            tabular, nodes, mask, region, use_causal=mode != "tabular"
        )
        if mode == "tabular":

            loss = mse(baseline, target)
        elif mode == "causal":
            residual_target = target - baseline.detach()
            loss = mse(correction, residual_target)
        else:
            residual_target = target - baseline.detach()
            prediction_loss = (
                0.9 * mse(output, target)
                + 0.1 * smooth(output, target)
            )
            loss = prediction_loss + 0.20 * mse(
                correction, residual_target
            )
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()


def stage(
    name, model, loaders, optimizer, scheduler, device, y_mean, y_std,
    epochs, patience,
):
    mse, smooth = nn.MSELoss(), nn.SmoothL1Loss(beta=0.25)
    initial_valid = evaluate(
        model, loaders["validation"], device, y_mean, y_std,
        use_causal=name != "tabular",
    )[0]
    best_score = (
        initial_valid["rmse"] if name == "tabular"
        else initial_valid["rmse"] + 0.4 * initial_valid["mae"]
    )
    best_state, stale = copy.deepcopy(model.state_dict()), 0
    print(f"\nStage: {name}", flush=True)
    print(
        f"{name} initial checkpoint | "
        f"{text('Valid', initial_valid)}",
        flush=True,
    )
    for epoch in range(1, epochs + 1):
        run_epoch(
            model, loaders["train_fit"], optimizer, device,
            name, mse, smooth,
        )
        valid, baseline, _, correction = evaluate(
            model, loaders["validation"], device, y_mean, y_std,
            use_causal=name != "tabular",
        )
        score = (
            valid["rmse"] if name == "tabular"
            else valid["rmse"] + 0.4 * valid["mae"]
        )
        if scheduler is not None:
            scheduler.step(score)
        if epoch == 1 or epoch % 5 == 0:
            test = evaluate(
                model, loaders["test"], device, y_mean, y_std,
                use_causal=name != "tabular",
            )[0]
            print(
                f"{name} [{epoch:03d}/{epochs}] "
                f"| {text('Valid', valid)} "
                f"| {text('Test', test)} "
                f"| baseline_valid_rmse={baseline['rmse']:.4f} "
                f"| correction={correction:.4f}",
                flush=True,
            )
        if score < best_score:
            best_score, stale = score, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if stale >= patience:
            print(f"{name}: early stop at epoch {epoch}", flush=True)
            break
    model.load_state_dict(best_state)
    return best_score


def capture_stage_metrics(
    model, loaders, device, y_mean, y_std, use_causal,
):
    captured = {}
    for split in ("train", "validation", "test"):
        full, no_causal, _, correction = evaluate(
            model, loaders[split], device, y_mean, y_std, use_causal
        )
        captured[split] = {
            "full": full,
            "no_causal": no_causal,
            "mean_abs_correction": correction,
        }
    return captured


O2_LAGS = 3


class AutoregressiveO2Dataset(O2Dataset):
    def __init__(
        self, frame, variable_mean, variable_std, tab_mean, tab_std,
        target_mean, target_std,
    ):
        sorted_frame = frame.sort_values(
            GROUP_COLUMNS + ["month"]
        ).reset_index(drop=True)
        super().__init__(
            sorted_frame, variable_mean, variable_std, tab_mean, tab_std,
            target_mean, target_std,
        )
        scaled_o2 = (
            sorted_frame[TARGET].to_numpy(np.float32) - target_mean
        ) / target_std
        scaled_frame = pd.Series(scaled_o2)
        group_keys = [
            sorted_frame[column] for column in GROUP_COLUMNS
        ]
        history, availability = [], []
        for lag in range(1, O2_LAGS + 1):
            lagged = scaled_frame.groupby(
                group_keys, sort=False
            ).shift(lag)
            availability.append(
                lagged.notna().to_numpy(dtype=np.float32)
            )
            history.append(lagged.fillna(0.0).to_numpy(np.float32))
        history = np.stack(history, axis=1)
        availability = np.stack(availability, axis=1)




        current_dim = len(CURRENT_FEATURES)
        self.tabular = np.concatenate([
            self.tabular[:, :current_dim],
            history,
            availability,
            self.tabular[:, current_dim:],
        ], axis=1).astype(np.float32)


def stage_snapshot(model, loaders, device, y_mean, y_std, use_causal):
    return capture_stage_metrics(
        model, loaders, device, y_mean, y_std, use_causal
    )


def main():
    torch.set_float32_matmul_precision("high")
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    set_seed()
    frames = {
        "train": pd.read_csv(DATA_DIR / "o2_train.csv"),
        "validation": pd.read_csv(DATA_DIR / "o2_valid.csv"),
        "test": pd.read_csv(DATA_DIR / "o2_test.csv"),
    }
    train = frames["train"]
    variable_scaler = StandardScaler().fit(train[VARIABLES])
    tabular_scaler = StandardScaler().fit(train[CURRENT_FEATURES])
    target_scaler = StandardScaler().fit(train[[TARGET]])
    variable_mean = variable_scaler.mean_.astype(np.float32)
    variable_std = variable_scaler.scale_.astype(np.float32)
    tab_mean = tabular_scaler.mean_.astype(np.float32)
    tab_std = tabular_scaler.scale_.astype(np.float32)
    y_mean = float(target_scaler.mean_[0])
    y_std = float(target_scaler.scale_[0])
    datasets = {
        name: AutoregressiveO2Dataset(
            frame, variable_mean, variable_std, tab_mean, tab_std,
            y_mean, y_std,
        )
        for name, frame in frames.items()
    }
    loaders = {
        "train_fit": DataLoader(
            datasets["train"], batch_size=BATCH_SIZE,
            shuffle=True, num_workers=0, pin_memory=True,
        ),
        **{
            name: DataLoader(
                dataset, batch_size=BATCH_SIZE * 2,
                shuffle=False, num_workers=0, pin_memory=True,
            )
            for name, dataset in datasets.items()
        },
    }
    counts = np.bincount(datasets["train"].region)
    _, causal = build_adjacencies()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tabular_dim = len(CURRENT_FEATURES) + O2_LAGS * 2
    model = DualChannelCausalGNN(
        tabular_dim, causal, len(counts)
    ).to(device)
    stage_scores, stage_metrics = {}, {}


    for parameter in model.causal_parameters():
        parameter.requires_grad = False
    if TABULAR_CHECKPOINT.exists():
        saved = torch.load(
            TABULAR_CHECKPOINT, map_location=device, weights_only=True
        )
        tabular_state = {
            key.removeprefix("tabular."): value
            for key, value in saved.items()
            if key.startswith("tabular.")
        }
        model.tabular.load_state_dict(tabular_state, strict=True)
        stage_scores["autoregressive_tabular"] = evaluate(
            model, loaders["validation"], device, y_mean, y_std, False
        )[0]["rmse"]
        print(f"Reused Tabular checkpoint: {TABULAR_CHECKPOINT}", flush=True)
    else:
        optimizer = torch.optim.AdamW(
            model.tabular.parameters(), lr=5e-4, weight_decay=1e-4
        )
        stage_scores["autoregressive_tabular"] = stage(
            "tabular", model, loaders, optimizer, None, device,
            y_mean, y_std, PRETRAIN_EPOCHS, PATIENCE,
        )
    torch.save(
        model.state_dict(), RESULT_DIR / "stage1_autoregressive_tabular.pt"
    )
    stage_metrics["autoregressive_tabular"] = stage_snapshot(
        model, loaders, device, y_mean, y_std, False
    )


    for parameter in model.tabular.parameters():
        parameter.requires_grad = False
    for parameter in model.causal_parameters():
        parameter.requires_grad = True
    optimizer = torch.optim.AdamW(
        model.causal_parameters(), lr=4e-4, weight_decay=3e-4
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=15, min_lr=1e-6
    )
    stage_scores["causal"] = stage(
        "causal", model, loaders, optimizer, scheduler, device,
        y_mean, y_std, CAUSAL_EPOCHS, PATIENCE,
    )
    torch.save(model.state_dict(), RESULT_DIR / "stage2_causal.pt")
    stage_metrics["causal"] = stage_snapshot(
        model, loaders, device, y_mean, y_std, True
    )


    for parameter in model.parameters():
        parameter.requires_grad = True
    optimizer = torch.optim.AdamW([
        {"params": model.tabular.parameters(), "lr": 2e-5},
        {"params": model.causal_parameters(), "lr": 2e-4},
    ], weight_decay=3e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=15, min_lr=1e-6
    )
    stage_scores["joint"] = stage(
        "joint", model, loaders, optimizer, scheduler, device,
        y_mean, y_std, FINETUNE_EPOCHS, PATIENCE,
    )
    torch.save(model.state_dict(), RESULT_DIR / "stage3_joint.pt")
    stage_metrics["joint"] = stage_snapshot(
        model, loaders, device, y_mean, y_std, True
    )

    output = {
        "assumption": (
            "Observed O2(t-1:t-3) is available at inference; "
            "no current or future O2 is used."
        ),
        "stage_scores": stage_scores,
        "stage_metrics": stage_metrics,
        "regions": {},
    }
    reference = stage_metrics["autoregressive_tabular"]
    for split in ("train", "validation", "test"):
        full, no_causal, regions, correction = evaluate(
            model, loaders[split], device, y_mean, y_std, True
        )
        tabular_reference = reference[split]["full"]
        output[split] = {
            "causal_system": full,
            "autoregressive_tabular_reference": tabular_reference,
            "causal_system_rmse_gain": (
                tabular_reference["rmse"] - full["rmse"]
            ),
            "causal_system_mae_gain": (
                tabular_reference["mae"] - full["mae"]
            ),
            "final_pcmci_ablation": no_causal,
            "pcmci_ablation_rmse_gain": (
                no_causal["rmse"] - full["rmse"]
            ),
            "mean_abs_correction": correction,
        }
        output["regions"][split] = regions
        print(
            f"{split} | {text('CausalSystem', full)} "
            f"| {text('AR-Tabular', tabular_reference)} "
            f"| CAUSAL_GAIN="
            f"{tabular_reference['rmse'] - full['rmse']:+.4f}",
            flush=True,
        )
        print(
            f"{split:>10} | RMSE={full['rmse']:.4f} | "
            f"MAE={full['mae']:.4f} | R2={full['r2']:.4f}",
            flush=True,
        )
        for region_id, region_metrics in sorted(regions.items()):
            print(
                f"{split:>10} | Biome_{region_id + 1} | "
                f"RMSE={region_metrics['rmse']:.4f} | "
                f"MAE={region_metrics['mae']:.4f} | "
                f"R2={region_metrics['r2']:.4f}",
                flush=True,
            )
    output["gates"] = {
        "region": (
            0.05 + 0.45 * torch.sigmoid(model.region_gate_logits)
        ).detach().cpu().tolist(),
        "layers": torch.sigmoid(
            model.causal_encoder.layer_gates
        ).detach().cpu().tolist(),
    }
    torch.save(model.state_dict(), RESULT_DIR / "best_model.pt")
    (RESULT_DIR / "metrics.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )
    print(f"Gates: {output['gates']}", flush=True)


if __name__ == "__main__":
    main()
