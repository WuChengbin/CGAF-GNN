import argparse
import copy
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import causal_graph_base as base

DATA_DIR = ROOT / "Dataset" / "Dataset_29l_ob"
WINDOW_DIR = DATA_DIR / "WindowSamples_721"
RESULTS_ROOT = ROOT / "results"
RESULT_DIR = RESULTS_ROOT / "CGAF-GNN"
V4_CHECKPOINT = ROOT / "weight" / "best_model.pt"
LAGS = 3
BATCH_SIZE = 4096
TABULAR_EPOCHS = 400
GNN_EPOCHS = 400
FUSION_EPOCHS = 300
JOINT_EPOCHS = 450
MAE_EPOCHS = 300


def safe_scale(scale):
    return np.where(np.isfinite(scale) & (scale > 1e-8), scale, 1.0).astype(np.float32)


class ResNetBlock(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(width, width),
        )

    def forward(self, value):
        return value + self.net(value)


class FullHistoryTabularResNet(nn.Module):
    """The full-history LayerNorm/GELU ResNet used by the adaptive baseline."""
    def __init__(self, context_dim, feature_indices):
        super().__init__()
        self.context_dim = context_dim
        self.register_buffer(
            "feature_indices", torch.as_tensor(feature_indices, dtype=torch.long)
        )
        self.input = nn.Sequential(nn.Linear(len(feature_indices), 256), nn.GELU())
        self.blocks = nn.Sequential(
            ResNetBlock(256, .12), ResNetBlock(256, .10), ResNetBlock(256, .08)
        )
        self.head = nn.Sequential(
            nn.LayerNorm(256), nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1)
        )

    def forward(self, context):
        features = context.index_select(1, self.feature_indices)
        return self.head(self.blocks(self.input(features))).squeeze(1)


class ContextGraphBlock(nn.Module):
    """Fuse the center sample with its temporal message."""

    def __init__(self, hidden, dropout=0.10):
        super().__init__()
        self.message = nn.Sequential(
            nn.Linear(hidden * 2, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.gate = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.Sigmoid())
        self.norm = nn.LayerNorm(hidden)

    def forward(self, center, temporal):
        joined = torch.cat([center, temporal], dim=1)
        return self.norm(center + self.gate(joined) * self.message(joined))


class SpatioTemporalCausalGNN(base.DualChannelCausalGNN):
    """Variable-level causal GNN followed by sample-level context propagation."""

    SAMPLE_HIDDEN = 128

    def __init__(self, tabular_dim, adjacency, num_regions, num_depths):
        super().__init__(tabular_dim, adjacency, num_regions)
        self.history_indices = list(range(
            len(base.CURRENT_FEATURES),
            len(base.CURRENT_FEATURES) + base.O2_LAGS * 2,
        ))
        self.pool_query = nn.Parameter(torch.randn(base.HIDDEN) * 0.02)
        self.depth_embedding = nn.Embedding(num_depths, 8)
        graph_dim = base.HIDDEN * 2 + 12 + base.SPATIAL_HIDDEN + 6 + 8
        self.graph_projection = nn.Sequential(
            nn.LayerNorm(graph_dim),
            nn.Linear(graph_dim, self.SAMPLE_HIDDEN), nn.GELU(),
        )
        self.local_encoder = nn.Sequential(
            nn.Linear(tabular_dim, self.SAMPLE_HIDDEN),
            nn.LayerNorm(self.SAMPLE_HIDDEN), nn.GELU(), nn.Dropout(0.08),
        )
        self.context_encoder = nn.Sequential(
            nn.Linear(tabular_dim, self.SAMPLE_HIDDEN),
            nn.LayerNorm(self.SAMPLE_HIDDEN), nn.GELU(),
        )
        self.temporal_missing = nn.Parameter(torch.zeros(self.SAMPLE_HIDDEN))
        self.context_blocks = nn.ModuleList([
            ContextGraphBlock(self.SAMPLE_HIDDEN, 0.10),
            ContextGraphBlock(self.SAMPLE_HIDDEN, 0.06),
        ])
        self.output_head = nn.Sequential(
            nn.Linear(self.SAMPLE_HIDDEN, 64), nn.GELU(),
            nn.Dropout(0.06), nn.Linear(64, 1),
        )


class AttentionSpatioTemporalGNN(SpatioTemporalCausalGNN):
    """Causal GNN with learned temporal and variable attention."""

    def __init__(self, tabular_dim, adjacency, num_regions, num_depths):
        super().__init__(tabular_dim, adjacency, num_regions, num_depths)
        hidden = self.SAMPLE_HIDDEN
        self.temporal_neighbor_encoder = nn.Sequential(
            nn.Linear(tabular_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
        )
        self.temporal_lag_embedding = nn.Embedding(LAGS, hidden)
        self.temporal_attention = nn.Sequential(
            nn.Linear(hidden * 2, 64), nn.GELU(), nn.Linear(64, 1),
        )
        self.biome_heads = nn.ModuleList([
            copy.deepcopy(self.output_head) for _ in range(num_regions)
        ])
        nn.init.zeros_(self.temporal_attention[-1].weight)
        nn.init.zeros_(self.temporal_attention[-1].bias)

    def forward(self, tabular, values, node_mask, region, depth_id,
                temporal_context, temporal_available, teacher=None):
        if teacher is None:
            with torch.no_grad():
                teacher = self.tabular(tabular[:, :self.tabular_dim])
        nodes = (
            values.unsqueeze(-1) * self.node_scale(self.node_types)
            + self.node_bias(self.node_types)
            + self.lag_embedding(self.lag_ids)
        )
        mask = node_mask.unsqueeze(-1)
        nodes = nodes * mask
        nodes[:, base.O2_NODE] = self.o2_query
        encoded = self.causal_encoder(
            nodes, self.positive_adjacency[region],
            self.negative_adjacency[region], mask,
        )
        variable_logits = torch.einsum(
            "bnh,h->bn", encoded, self.pool_query
        ).masked_fill(node_mask == 0, -1e4)
        variable_attention = torch.softmax(variable_logits, dim=1)
        pooled = torch.einsum("bn,bnh->bh", variable_attention, encoded)
        graph_features = torch.cat([
            encoded[:, base.O2_NODE], pooled,
            self.region_embedding(region),
            self.spatial_encoder(tabular[:, self.spatial_indices]),
            tabular[:, self.history_indices],
            self.depth_embedding(depth_id),
        ], dim=1)
        center = self.graph_projection(graph_features) + self.local_encoder(
            tabular[:, :self.tabular_dim]
        )
        temporal_nodes = self.temporal_neighbor_encoder(temporal_context)
        lag_ids = torch.arange(LAGS, device=tabular.device)
        temporal_nodes = temporal_nodes + self.temporal_lag_embedding(lag_ids)
        temporal_query = center.unsqueeze(1).expand_as(temporal_nodes)
        temporal_logits = self.temporal_attention(torch.cat([
            temporal_query, temporal_nodes
        ], dim=2)).squeeze(-1)
        temporal_logits = temporal_logits.masked_fill(
            temporal_available == 0, -1e4
        )
        temporal_weights = torch.softmax(temporal_logits, dim=1)
        temporal_message = torch.einsum(
            "bk,bkh->bh", temporal_weights, temporal_nodes
        )
        temporal_message = torch.where(
            temporal_available.any(dim=1, keepdim=True), temporal_message,
            self.temporal_missing.expand_as(temporal_message),
        )
        for block in self.context_blocks:
            center = block(center, temporal_message)
        expert_predictions = torch.stack([
            head(center).squeeze(-1) for head in self.biome_heads
        ], dim=1)
        prediction = expert_predictions.gather(1, region[:, None]).squeeze(1)
        attention = torch.cat([temporal_weights, variable_attention], dim=1)
        return prediction, teacher, attention


class GNNMajorityFusion(AttentionSpatioTemporalGNN):
    """Attention ST-GNN fused with the autoregressive tabular teacher."""

    def __init__(self, tabular_dim, adjacency, num_regions, num_depths):
        super().__init__(tabular_dim, adjacency, num_regions, num_depths)
        self.region_fusion_logits = nn.Parameter(torch.full((num_regions,), -1.4))
        fusion_dim = 3 + 2 + 12
        self.fusion_network = nn.Sequential(
            nn.LayerNorm(fusion_dim), nn.Linear(fusion_dim, 24), nn.GELU(),
            nn.Linear(24, 1),
        )
        nn.init.zeros_(self.fusion_network[-1].weight)
        nn.init.zeros_(self.fusion_network[-1].bias)
        self.month_indices = [
            base.CURRENT_FEATURES.index("month_sin"),
            base.CURRENT_FEATURES.index("month_cos"),
        ]


class UnboundedAdaptiveFusion(GNNMajorityFusion):
    """Final adaptive fusion model used by this benchmark."""

    def __init__(self, tabular_dim, adjacency, num_regions, num_depths):
        super().__init__(tabular_dim, adjacency, num_regions, num_depths)
        self.adaptive_region_logits = nn.Parameter(torch.zeros(num_regions))
        fusion_dim = 3 + 2 + 12 + 8
        self.adaptive_fusion_network = nn.Sequential(
            nn.LayerNorm(fusion_dim), nn.Linear(fusion_dim, 24), nn.GELU(),
            nn.Linear(24, 1),
        )
        self.correction_network = nn.Sequential(
            nn.LayerNorm(fusion_dim), nn.Linear(fusion_dim, 24), nn.GELU(),
            nn.Dropout(0.04), nn.Linear(24, 1),
        )
        nn.init.zeros_(self.adaptive_fusion_network[-1].weight)
        nn.init.zeros_(self.adaptive_fusion_network[-1].bias)
        nn.init.zeros_(self.correction_network[-1].weight)
        nn.init.zeros_(self.correction_network[-1].bias)

    def adaptive_fusion_parameters(self):
        return [
            self.adaptive_region_logits,
            *self.adaptive_fusion_network.parameters(),
            *self.correction_network.parameters(),
        ]

    def forward(self, tabular, values, node_mask, region, depth_id,
                temporal_context, temporal_available, teacher=None):
        gnn, teacher, attention = AttentionSpatioTemporalGNN.forward(
            self, tabular, values, node_mask, region, depth_id,
            temporal_context, temporal_available, teacher=teacher,
        )
        return self.fuse_predictions(tabular, region, depth_id, gnn, teacher, attention)

    def fuse_predictions(self, tabular, region, depth_id, gnn, teacher, attention):
        fusion_features = torch.cat([
            gnn.unsqueeze(1), teacher.unsqueeze(1),
            (teacher - gnn).unsqueeze(1),
            tabular[:, self.month_indices], self.region_embedding(region),
            self.depth_embedding(depth_id),
        ], dim=1)
        sample_adjustment = 0.75 * torch.tanh(
            self.adaptive_fusion_network(fusion_features).squeeze(1)
        )
        tabular_share = torch.sigmoid(
            self.adaptive_region_logits[region] + sample_adjustment
        )
        blend = (1.0 - tabular_share) * gnn + tabular_share * teacher
        correction = 0.08 * torch.tanh(
            self.correction_network(fusion_features).squeeze(1)
        )
        final = blend + correction
        return final, gnn, teacher, tabular_share, attention


class PanelStore:
    def __init__(self, *, retain_initial_months=False):
        self.retain_initial_months = retain_initial_months
        self.sparse_rows = False




        if WINDOW_DIR.exists():
            self._init_window_store()
            return
        files = sorted(DATA_DIR.glob("20*/*.csv"))
        if len(files) != 132:
            raise RuntimeError(f"Expected 132 monthly CSVs, found {len(files)}")

        frames, years, months = [], [], []
        wanted = [
            "points", "longitude", "latitude", base.REGION,
            *base.VARIABLES, base.TARGET,
        ]
        for index, path in enumerate(files, 1):
            match = re.search(r"(20\d{2})(\d{2})_fixed\.csv$", path.name)
            if not match:
                raise ValueError(f"Cannot parse year/month from {path.name}")
            year, month = map(int, match.groups())
            frame = pd.read_csv(path, usecols=wanted).sort_values("points")
            if len(frame) != 10000 or not np.array_equal(
                frame["points"].to_numpy(), np.arange(10000)
            ):
                raise RuntimeError(f"Point ordering is incomplete in {path}")
            frames.append(frame)
            years.append(year)
            months.append(month)
            if index == 1 or index % 12 == 0:
                print(f"Loaded panel month {index:03d}/132: {year}-{month:02d}", flush=True)

        self.years = np.asarray(years, dtype=np.int16)
        self.months = np.asarray(months, dtype=np.int8)
        self.points = frames[0]["points"].to_numpy(np.int32)
        self.longitude = frames[0]["longitude"].to_numpy(np.float32)
        self.latitude = frames[0]["latitude"].to_numpy(np.float32)
        self.region = frames[0][base.REGION].to_numpy(np.int64)
        self.raw_variables = np.stack([
            frame[base.VARIABLES].to_numpy(np.float32) for frame in frames
        ])
        self.raw_o2 = np.stack([
            frame[base.TARGET].to_numpy(np.float32) for frame in frames
        ])

        split_path = WINDOW_DIR / "point_split.csv"
        if not split_path.exists():
            raise FileNotFoundError(
                f"Missing {split_path}. Run prepare_window_samples.py --split-mode spatial first."
            )
        point_split = pd.read_csv(split_path, usecols=["points", "split"])
        if point_split["points"].duplicated().any():
            raise ValueError(f"Duplicate points in {split_path}")
        assignment = point_split.set_index("points")["split"]
        self.point_split = assignment.reindex(self.points).to_numpy()
        if pd.isna(self.point_split).any():
            raise ValueError("point_split.csv does not contain every panel point")
        self.train_points = self.point_split == "train"

        train_variables = self.raw_variables[:, self.train_points]
        variable_mean = np.nanmean(train_variables, axis=(0, 1)).astype(np.float32)
        variable_std = safe_scale(np.nanstd(train_variables, axis=(0, 1)))
        self.variable_mask = np.isfinite(self.raw_variables)
        self.variables = (self.raw_variables - variable_mean) / variable_std
        self.variables = np.nan_to_num(self.variables, nan=0.0).astype(np.float32)

        train_o2 = self.raw_o2[:, self.train_points]
        self.target_mean = float(np.nanmean(train_o2))
        self.target_std = float(np.nanstd(train_o2))
        if not np.isfinite(self.target_std) or self.target_std < 1e-8:
            self.target_std = 1.0
        self.o2_mask = np.isfinite(self.raw_o2)
        self.o2 = np.nan_to_num(
            (self.raw_o2 - self.target_mean) / self.target_std, nan=0.0
        ).astype(np.float32)

        month_angle = 2.0 * np.pi * (self.months.astype(np.float32) - 1.0) / 12.0
        lon_rad = np.deg2rad(self.longitude)
        lat_rad = np.deg2rad(self.latitude)
        static = np.column_stack([
            self.longitude, self.latitude,
            np.sin(lon_rad), np.cos(lon_rad),
            np.sin(lat_rad), np.cos(lat_rad),
        ]).astype(np.float32)


        raw_current = np.empty(
            (len(files), len(self.points), len(base.CURRENT_FEATURES)), dtype=np.float32
        )
        feature_values = {
            "longitude": np.broadcast_to(self.longitude, (len(files), len(self.points))),
            "latitude": np.broadcast_to(self.latitude, (len(files), len(self.points))),
            base.REGION: np.broadcast_to(self.region, (len(files), len(self.points))),
            "month": np.broadcast_to(self.months[:, None], (len(files), len(self.points))),
            "month_sin": np.broadcast_to(np.sin(month_angle)[:, None], (len(files), len(self.points))),
            "month_cos": np.broadcast_to(np.cos(month_angle)[:, None], (len(files), len(self.points))),
            "lon_sin": np.broadcast_to(static[:, 2], (len(files), len(self.points))),
            "lon_cos": np.broadcast_to(static[:, 3], (len(files), len(self.points))),
            "lat_sin": np.broadcast_to(static[:, 4], (len(files), len(self.points))),
            "lat_cos": np.broadcast_to(static[:, 5], (len(files), len(self.points))),
        }
        for variable_id, variable in enumerate(base.VARIABLES):
            feature_values[variable] = self.raw_variables[:, :, variable_id]
        for feature_id, feature in enumerate(base.CURRENT_FEATURES):
            raw_current[:, :, feature_id] = feature_values[feature]

        train_current = raw_current[:, self.train_points]
        tab_mean = np.nanmean(train_current, axis=(0, 1)).astype(np.float32)
        tab_std = safe_scale(np.nanstd(train_current, axis=(0, 1)))
        current = (raw_current - tab_mean) / tab_std
        current = np.nan_to_num(current, nan=0.0).astype(np.float32)

        histories, availability = [], []
        for lag in range(1, LAGS + 1):
            history = np.zeros_like(self.o2)
            present = np.zeros_like(self.o2, dtype=np.float32)
            history[lag:] = self.o2[:-lag]
            present[lag:] = self.o2_mask[:-lag]
            histories.append(history)
            availability.append(present)
        compact_tabular = np.concatenate([
            current,
            np.stack(histories, axis=2),
            np.stack(availability, axis=2),
        ], axis=2).astype(np.float32)



        year_value = self.years.astype(np.float32)
        year_value = (year_value - year_value.mean()) / max(float(year_value.std()), 1e-6)
        year_feature = np.broadcast_to(
            year_value[:, None, None], (len(files), len(self.points), 1)
        ).astype(np.float32)
        variable_history = np.concatenate([
            np.concatenate([
                np.zeros_like(self.variables[:lag]), self.variables[:-lag]
            ], axis=0)
            for lag in range(1, LAGS + 1)
        ], axis=2)
        variable_masks = np.concatenate([
            self.variable_mask.astype(np.float32),
            *[
                np.concatenate([
                    np.zeros_like(self.variable_mask[:lag], dtype=np.float32),
                    self.variable_mask[:-lag].astype(np.float32),
                ], axis=0)
                for lag in range(1, LAGS + 1)
            ],
        ], axis=2)
        self.tabular = np.concatenate([
            compact_tabular, year_feature, variable_history, variable_masks,
        ], axis=2).astype(np.float32)
        self.tabular_dim = self.tabular.shape[2]

        current_index = {name: i for i, name in enumerate(base.CURRENT_FEATURES)}
        year_index = compact_tabular.shape[2]
        history_start = year_index + 1
        mask_start = history_start + LAGS * len(base.VARIABLES)
        self.tabular_feature_indices = [
            current_index["longitude"], current_index["latitude"],
            current_index[base.REGION], year_index, current_index["month"],
            *[current_index[name] for name in base.VARIABLES],
            *range(history_start, mask_start),
            *range(mask_start, mask_start + (LAGS + 1) * len(base.VARIABLES)),
            *range(len(base.CURRENT_FEATURES), len(base.CURRENT_FEATURES) + LAGS * 2),
        ]
        if len(self.tabular_feature_indices) != 195:
            raise RuntimeError(
                f"Expected 195 Tabular ResNet features, got {len(self.tabular_feature_indices)}"
            )

    def _init_window_store(self):


        self.sparse_rows = True
        print(f"Window source: {WINDOW_DIR.resolve()}", flush=True)
        split_names = ("train", "validation", "test")
        paths = [
            (split_name, path)
            for split_name in split_names
            for path in sorted((WINDOW_DIR / split_name).glob("o2_windows_*dbar.csv"))
        ]
        if not paths:
            raise FileNotFoundError(f"No depth window CSVs found under {WINDOW_DIR}")

        value_columns = [
            f"{variable}_{suffix}"
            for suffix in ("t", "t-1", "t-2", "t-3")
            for variable in base.VARIABLES
        ]
        mask_columns = [f"{column}_mask" for column in value_columns]
        o2_columns = [f"o2_t-{lag}" for lag in range(1, LAGS + 1)]
        o2_mask_columns = [f"{column}_mask" for column in o2_columns]
        metadata = [
            "points", "longitude", "latitude", "region_id", "depth_indices",
            "year", "month", "o2_target",
        ]
        usecols = [*metadata, *value_columns, *mask_columns, *o2_columns, *o2_mask_columns]



        def eligible(frame):
            if self.retain_initial_months:
                return np.ones(len(frame), dtype=bool)
            return frame.year * 100 + frame.month >= 201404

        total_rows = 0
        excluded_rows = 0
        for _, path in paths:
            dates = pd.read_csv(path, usecols=["year", "month"])
            retained = int(eligible(dates).sum())
            total_rows += retained
            excluded_rows += len(dates) - retained
        print(f"Targets start at 2014-04 | skipped initial rows={excluded_rows:,}", flush=True)

        variable_count = len(base.VARIABLES)
        self.raw_variables = np.empty((total_rows, LAGS + 1, variable_count), np.float32)
        self.variable_mask = np.empty((total_rows, LAGS + 1, variable_count), bool)
        self.raw_o2_history = np.empty((total_rows, LAGS), np.float32)
        self.o2_history_mask = np.empty((total_rows, LAGS), bool)
        self.raw_o2 = np.empty(total_rows, np.float32)
        self.points = np.empty(total_rows, np.int32)
        self.longitude = np.empty(total_rows, np.float32)
        self.latitude = np.empty(total_rows, np.float32)
        self.region = np.empty(total_rows, np.int64)
        self.depth_indices = np.empty(total_rows, np.int16)
        self.years = np.empty(total_rows, np.int16)
        self.months = np.empty(total_rows, np.int8)
        self.point_split = np.empty(total_rows, dtype="U10")

        offset = 0
        for file_number, (split_name, path) in enumerate(paths, 1):
            frame = pd.read_csv(path, usecols=usecols)
            frame = frame.loc[eligible(frame)].reset_index(drop=True)
            count = len(frame)
            rows = slice(offset, offset + count)
            values = frame[value_columns].to_numpy(dtype=np.float32).reshape(
                count, LAGS + 1, variable_count
            )
            masks = frame[mask_columns].to_numpy(dtype=np.int8).reshape(
                count, LAGS + 1, variable_count
            )
            self.raw_variables[rows] = values
            self.variable_mask[rows] = masks.astype(bool)
            self.raw_o2_history[rows] = frame[o2_columns].to_numpy(dtype=np.float32)
            self.o2_history_mask[rows] = frame[o2_mask_columns].to_numpy(
                dtype=np.int8
            ).astype(bool)
            self.raw_o2[rows] = frame.o2_target.to_numpy(dtype=np.float32)
            self.points[rows] = frame.points.to_numpy(dtype=np.int32)
            self.longitude[rows] = frame.longitude.to_numpy(dtype=np.float32)
            self.latitude[rows] = frame.latitude.to_numpy(dtype=np.float32)
            self.region[rows] = frame.region_id.to_numpy(dtype=np.int64)
            self.depth_indices[rows] = frame.depth_indices.to_numpy(dtype=np.int16)
            self.years[rows] = frame.year.to_numpy(dtype=np.int16)
            self.months[rows] = frame.month.to_numpy(dtype=np.int8)
            self.point_split[rows] = split_name
            offset += count
            print(
                f"Loaded sparse windows {file_number:02d}/{len(paths)}: "
                f"{split_name}/{path.name} ({count:,} rows)", flush=True,
            )
        if offset != total_rows:
            raise RuntimeError(f"Expected retained rows={total_rows:,}, loaded rows={offset:,}")
        if not np.isin(self.region, np.arange(5)).all():
            raise ValueError("OB window region_id must contain only 0..4")

        self.depth_values = np.sort(np.unique(self.depth_indices))
        self.depth_id = np.searchsorted(
            self.depth_values, self.depth_indices
        ).astype(np.int64)
        train_rows = self.point_split == "train"
        train_current = np.where(
            self.variable_mask[train_rows, 0], self.raw_variables[train_rows, 0], np.nan
        )
        variable_mean = np.nanmean(train_current, axis=0).astype(np.float32)
        variable_std = safe_scale(np.nanstd(train_current, axis=0))
        self.variables = np.nan_to_num(
            (self.raw_variables - variable_mean[None, None, :])
            / variable_std[None, None, :],
            nan=0.0,
        ).astype(np.float32)
        self.target_mean = float(np.nanmean(self.raw_o2[train_rows]))
        self.target_std = float(np.nanstd(self.raw_o2[train_rows]))
        if not np.isfinite(self.target_std) or self.target_std < 1e-8:
            self.target_std = 1.0
        self.o2 = np.nan_to_num(
            (self.raw_o2 - self.target_mean) / self.target_std, nan=0.0
        ).astype(np.float32)
        self.o2_history = np.nan_to_num(
            (self.raw_o2_history - self.target_mean) / self.target_std, nan=0.0
        ).astype(np.float32)
        self.o2_mask = np.isfinite(self.raw_o2)
        self.year_mean = float(self.years[train_rows].mean())
        self.year_std = max(float(self.years[train_rows].std()), 1e-6)
        self.tabular_dim = (
            len(base.CURRENT_FEATURES) + LAGS * 2 + 2
            + LAGS * variable_count + (LAGS + 1) * variable_count
        )
        current_index = {name: i for i, name in enumerate(base.CURRENT_FEATURES)}
        region_index = len(base.CURRENT_FEATURES) + LAGS * 2
        year_index = region_index + 1
        history_start = year_index + 1
        mask_start = history_start + LAGS * variable_count
        self.tabular_feature_indices = [
            current_index["longitude"], current_index["latitude"],
            region_index, year_index, current_index["month"],
            *[current_index[name] for name in base.VARIABLES],
            *range(history_start, mask_start),
            *range(mask_start, mask_start + (LAGS + 1) * variable_count),
            *range(len(base.CURRENT_FEATURES), len(base.CURRENT_FEATURES) + LAGS * 2),
        ]

    def make_tabular(self, indices, lag=0):
        """Build center/lag context features for sparse observation rows."""
        indices = np.asarray(indices, dtype=np.int64)
        size = len(indices)
        result = np.zeros((size, self.tabular_dim), dtype=np.float32)
        current_count = len(base.CURRENT_FEATURES)
        current_index = {name: i for i, name in enumerate(base.CURRENT_FEATURES)}
        result[:, current_index["longitude"]] = self.longitude[indices]
        result[:, current_index["latitude"]] = self.latitude[indices]
        if lag <= LAGS:
            result[:, 2:2 + len(base.VARIABLES)] = self.variables[indices, lag]
        shifted = self.years[indices].astype(np.int32) * 12 + self.months[indices] - 1 - lag
        years, months0 = np.divmod(shifted, 12)
        months = months0 + 1
        angle = 2.0 * np.pi * (months.astype(np.float32) - 1.0) / 12.0
        lon_rad = np.deg2rad(self.longitude[indices])
        lat_rad = np.deg2rad(self.latitude[indices])
        result[:, current_index["month"]] = months
        result[:, current_index["month_sin"]] = np.sin(angle)
        result[:, current_index["month_cos"]] = np.cos(angle)
        result[:, current_index["lon_sin"]] = np.sin(lon_rad)
        result[:, current_index["lon_cos"]] = np.cos(lon_rad)
        result[:, current_index["lat_sin"]] = np.sin(lat_rad)
        result[:, current_index["lat_cos"]] = np.cos(lat_rad)

        o2_start = current_count
        for relative_lag in range(1, LAGS + 1):
            source_lag = lag + relative_lag
            if source_lag <= LAGS:
                result[:, o2_start + relative_lag - 1] = self.o2_history[
                    indices, source_lag - 1
                ]
                result[:, o2_start + LAGS + relative_lag - 1] = self.o2_history_mask[
                    indices, source_lag - 1
                ]
        region_index = o2_start + LAGS * 2
        result[:, region_index] = self.region[indices]
        year_index = region_index + 1
        result[:, year_index] = (years - self.year_mean) / self.year_std
        history_start = year_index + 1
        mask_start = history_start + LAGS * len(base.VARIABLES)
        for relative_lag in range(1, LAGS + 1):
            source_lag = lag + relative_lag
            if source_lag <= LAGS:
                start = history_start + (relative_lag - 1) * len(base.VARIABLES)
                result[:, start:start + len(base.VARIABLES)] = self.variables[
                    indices, source_lag
                ]
        for relative_lag in range(LAGS + 1):
            source_lag = lag + relative_lag
            if source_lag <= LAGS:
                start = mask_start + relative_lag * len(base.VARIABLES)
                result[:, start:start + len(base.VARIABLES)] = self.variable_mask[
                    indices, source_lag
                ]
        return result

    def _finish_arrays(self, times):
        self.years = np.asarray([pd.Timestamp(t).year for t in times], dtype=np.int16)
        self.o2_mask = np.isfinite(self.raw_o2)
        train = self.raw_variables[:, self.train_points]
        mean, std = np.nanmean(train, axis=(0,1)), safe_scale(np.nanstd(train, axis=(0,1)))
        self.variable_mask = np.isfinite(self.raw_variables)
        self.variables = np.nan_to_num((self.raw_variables-mean)/std, nan=0).astype(np.float32)
        to = self.raw_o2[:, self.train_points]
        self.target_mean, self.target_std = float(np.nanmean(to)), float(np.nanstd(to)) or 1.0
        self.o2 = np.nan_to_num((self.raw_o2-self.target_mean)/self.target_std, nan=0).astype(np.float32)
        month_angle = 2*np.pi*(self.months.astype(np.float32)-1)/12
        cur = np.concatenate([self.variables, self.variable_mask.astype(np.float32)], axis=2)
        hist = [np.concatenate([np.zeros_like(self.o2[:lag]), self.o2[:-lag]], axis=0)[...,None] for lag in range(1,LAGS+1)]
        hm = [np.concatenate([np.zeros_like(self.o2[:lag]), self.o2_mask[:-lag]], axis=0)[...,None].astype(np.float32) for lag in range(1,LAGS+1)]
        self.tabular = np.concatenate([cur, np.concatenate(hist+hm,axis=2)], axis=2).astype(np.float32)
        self.tabular_dim = self.tabular.shape[2]
        self.tabular_feature_indices = list(range(min(195, self.tabular_dim)))

    def split_indices(self, split):
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"Unknown split: {split}")
        if self.sparse_rows:
            return np.flatnonzero(
                (self.point_split == split) & self.o2_mask
            ).astype(np.int32)
        point_mask = self.point_split == split
        valid = point_mask[None, :] & self.o2_mask
        valid[:LAGS] = False
        return np.argwhere(valid).astype(np.int32)


class IndexDataset(Dataset):
    def __init__(self, indices):
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.indices[index]


class PanelCollator:
    def __init__(self, store):
        self.store = store

    def __call__(self, batch):
        index = np.asarray(batch, dtype=np.int64)
        if self.store.sparse_rows:
            size = len(index)
            nodes = np.zeros((size, base.NODE_COUNT), dtype=np.float32)
            mask = np.zeros_like(nodes)
            variable_count = len(base.VARIABLES)
            nodes[:, :variable_count] = self.store.variables[index, 0]
            mask[:, :variable_count] = self.store.variable_mask[index, 0]
            mask[:, base.O2_NODE] = 1.0
            start = variable_count + 1
            for lag in range(1, LAGS + 1):
                nodes[:, start:start + variable_count] = self.store.variables[index, lag]
                mask[:, start:start + variable_count] = self.store.variable_mask[index, lag]
                start += variable_count
            tabular = self.store.make_tabular(index)
            temporal = np.stack(
                [self.store.make_tabular(index, lag) for lag in range(1, LAGS + 1)],
                axis=1,
            )
            return tuple(torch.from_numpy(value) for value in (
                tabular, nodes, mask, self.store.region[index],
                self.store.depth_id[index], self.store.o2[index], temporal,
                self.store.o2_history_mask[index].astype(np.float32),
            ))
        times, points = index[:, 0], index[:, 1]
        size = len(index)
        nodes = np.zeros((size, base.NODE_COUNT), dtype=np.float32)
        mask = np.zeros_like(nodes)
        nodes[:, :len(base.VARIABLES)] = self.store.variables[times, points]
        mask[:, :len(base.VARIABLES)] = self.store.variable_mask[times, points]
        mask[:, base.O2_NODE] = 1.0
        start = len(base.VARIABLES) + 1
        for lag in range(1, LAGS + 1):
            nodes[:, start:start + len(base.VARIABLES)] = self.store.variables[times - lag, points]
            mask[:, start:start + len(base.VARIABLES)] = self.store.variable_mask[times - lag, points]
            start += len(base.VARIABLES)

        temporal = np.stack([
            self.store.tabular[times - lag, points] for lag in range(1, LAGS + 1)
        ], axis=1)
        temporal_available = np.stack([
            self.store.o2_mask[times - lag, points] for lag in range(1, LAGS + 1)
        ], axis=1).astype(np.float32)
        return tuple(torch.from_numpy(value) for value in (
            self.store.tabular[times, points], nodes, mask,
            self.store.region[points], self.store.o2[times, points],
            temporal, temporal_available,
        ))


def metrics(actual, predicted):
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
    }


@torch.no_grad()
def evaluate(model, loader, device, store):
    model.eval()
    truth, final_all, gnn_all, tabular_all = [], [], [], []
    region_all, depth_all, share_all = [], [], []
    for batch in loader:
        tabular, nodes, mask, region, depth_id, target, temporal, available = [
            value.to(device, non_blocking=True) for value in batch
        ]
        final, gnn, tabular_prediction, share, _ = model(
            tabular, nodes, mask, region, depth_id, temporal, available
        )
        truth.append(target.cpu().numpy())
        final_all.append(final.cpu().numpy())
        gnn_all.append(gnn.cpu().numpy())
        tabular_all.append(tabular_prediction.cpu().numpy())
        region_all.append(region.cpu().numpy())
        depth_all.append(depth_id.cpu().numpy())
        share_all.append(share.cpu().numpy())
    truth = np.concatenate(truth) * store.target_std + store.target_mean
    final_all = np.concatenate(final_all) * store.target_std + store.target_mean
    gnn_all = np.concatenate(gnn_all) * store.target_std + store.target_mean
    tabular_all = np.concatenate(tabular_all) * store.target_std + store.target_mean
    regions = np.concatenate(region_all)
    depths = np.concatenate(depth_all)
    shares = np.concatenate(share_all)
    return {
        "final": metrics(truth, final_all),
        "gnn": metrics(truth, gnn_all),
        "tabular": metrics(truth, tabular_all),
        "share": float(shares.mean()),
        "share_std": float(shares.std()),
        "share_by_region": {
            int(r): float(shares[regions == r].mean()) for r in np.unique(regions)
        },
        "share_by_depth": {
            int(store.depth_values[d]): float(shares[depths == d].mean())
            for d in np.unique(depths)
        },
        "regions": {
            int(r): metrics(truth[regions == r], final_all[regions == r])
            for r in np.unique(regions)
        },
    }


def loss_value(prediction, target, mae_weight):
    error = prediction - target
    return mae_weight * error.abs().mean() + (1.0 - mae_weight) * error.square().mean()


def train_epoch(model, loader, optimizer, device, stage):
    if stage == "tabular":
        model.train()
    else:


        model.eval()
    for batch in loader:
        tabular, nodes, mask, region, depth_id, target, temporal, available = [
            value.to(device, non_blocking=True) for value in batch
        ]
        optimizer.zero_grad(set_to_none=True)
        if stage == "tabular":
            prediction = model.tabular(tabular[:, :model.tabular_dim])
            loss = loss_value(prediction, target, 0.35)
        else:
            final, gnn, _, _, _ = model(
                tabular, nodes, mask, region, depth_id, temporal, available
            )
            prediction = gnn if stage == "gnn" else final
            mae_weight = 0.90 if stage == "mae" else (
                0.65 if stage == "joint" else 0.70
            )
            loss = loss_value(prediction, target, mae_weight)
        loss.backward()
        nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 2.5)
        optimizer.step()


def fit(stage, model, loaders, optimizer, scheduler, device, store, epochs, patience):
    best_state = copy.deepcopy(model.state_dict())
    initial = evaluate(model, loaders["validation"], device, store)
    selected = initial["final"]
    best_score = selected["mae"] + 0.12 * selected["rmse"]
    stale = 0
    print(
        f"{stage} [000/{epochs}] | Valid {base.text('', selected)} | "
        f"score={best_score:.4f}", flush=True,
    )
    for epoch in range(1, epochs + 1):
        train_epoch(model, loaders["train_fit"], optimizer, device, stage)
        validation = evaluate(model, loaders["validation"], device, store)
        selected = validation["final"]
        score = selected["mae"] + 0.12 * selected["rmse"]
        if scheduler is not None:
            scheduler.step(score)
        if score < best_score:
            best_score, stale = score, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0:
            train = evaluate(model, loaders["train"], device, store)
            key = "tabular" if stage == "tabular" else ("gnn" if stage == "gnn" else "final")
            print(
                f"{stage} [{epoch:03d}/{epochs}] | "
                f"Train {base.text('', train[key])} | "
                f"Valid {base.text('', selected)}", flush=True,
            )
        if stale >= patience:
            print(f"{stage}: early stop at epoch {epoch}", flush=True)
            break
    model.load_state_dict(best_state)
    print(f"{stage}: restored best checkpoint | score={best_score:.4f}", flush=True)
    return best_state, best_score


def set_trainable(model, stage):
    for parameter in model.parameters():
        parameter.requires_grad = False
    raise ValueError(f"No training stage in retained v4 evaluator: {stage}")


def make_optimizer(model, stage):
    """Use the staged, module-specific schedule from the best adaptive model."""
    if stage == "tabular":
        optimizer = torch.optim.AdamW(
            model.tabular.parameters(), lr=4e-4, weight_decay=2e-4
        )
    elif stage == "gnn":
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=2e-4, weight_decay=3e-4,
        )
    elif stage == "fusion":
        optimizer = torch.optim.AdamW(
            model.adaptive_fusion_parameters(), lr=4e-4, weight_decay=2e-4
        )
    elif stage == "joint":
        optimizer = torch.optim.AdamW([
            {"params": model.adaptive_fusion_network.parameters(), "lr": 5e-5},
            {"params": model.correction_network.parameters(), "lr": 4e-5},
            {"params": [model.adaptive_region_logits], "lr": 3e-5},
            {"params": model.biome_heads.parameters(), "lr": 1.5e-5},
        ], weight_decay=3e-4)
    else:
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=7e-6, weight_decay=5e-4,
        )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=15 if stage != "joint" else 18,
        min_lr=1e-7,
    )
    return optimizer, scheduler


def load_frozen_experts(model):
    """Load the complete, retained v4 model."""
    if not V4_CHECKPOINT.exists():
        raise FileNotFoundError(f"Required v4 checkpoint is missing: {V4_CHECKPOINT}")
    state = torch.load(V4_CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    print(f"Loaded anchored v4 checkpoint: {V4_CHECKPOINT}", flush=True)


def main(*, graph_only=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--inspect", action="store_true", help="prepare data but do not train")
    args = parser.parse_args()
    torch.set_float32_matmul_precision("high")
    base.set_seed()
    store = PanelStore()
    split_indices = {name: store.split_indices(name) for name in ("train", "validation", "test")}
    print(
        "Samples | " + " | ".join(f"{name}={len(ids):,}" for name, ids in split_indices.items()),
        flush=True,
    )
    print(
        f"Input missing={100 * (1 - store.variable_mask.mean()):.2f}% | "
        f"O2 missing={100 * (1 - store.o2_mask.mean()):.2f}% | "
        f"tabular_dim={store.tabular_dim}", flush=True,
    )
    if args.inspect:
        probe_ids = np.concatenate([ids[:2] for ids in split_indices.values()])
        probe = PanelCollator(store)(probe_ids)
        _, adjacency = base.build_adjacencies()
        probe_model = UnboundedAdaptiveFusion(
            store.tabular_dim, adjacency, int(store.region.max()) + 1,
            len(store.depth_values),
        )
        base.set_seed()
        probe_model.tabular = FullHistoryTabularResNet(
            store.tabular_dim, store.tabular_feature_indices
        )
        load_frozen_experts(probe_model)
        probe_model.eval()
        with torch.no_grad():
            prediction = probe_model(
                probe[0], probe[1], probe[2], probe[3],
                probe[4], probe[6], probe[7],
            )[0]
        if prediction.shape != (len(probe_ids),) or not torch.isfinite(prediction).all():
            raise RuntimeError("Sparse OB forward-pass validation failed")
        print(
            f"Sparse OB forward check passed | rows={len(probe_ids)} | "
            f"features={probe[0].shape[1]}", flush=True,
        )
        return

    collator = PanelCollator(store)
    train_ids = split_indices["train"]
    loaders = {
        "train_fit": DataLoader(
            IndexDataset(train_ids), batch_size=BATCH_SIZE, shuffle=True,
            num_workers=0, pin_memory=True, collate_fn=collator,
        ),
        **{
            name: DataLoader(IndexDataset(ids), batch_size=BATCH_SIZE * 2,
                             shuffle=False, num_workers=0, pin_memory=True,
                             collate_fn=collator)
            for name, ids in split_indices.items()
        },
    }
    _, adjacency = base.build_adjacencies()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UnboundedAdaptiveFusion(
        store.tabular_dim, adjacency, int(store.region.max()) + 1,
        len(store.depth_values),
    )

    base.set_seed()
    model.tabular = FullHistoryTabularResNet(
        store.tabular_dim, store.tabular_feature_indices
    )
    load_frozen_experts(model)
    model.to(device)
    print(f"Model: panel adaptive temporal-causal-GNN | device={device}", flush=True)
    print(
        f"Tabular teacher: {len(store.tabular_feature_indices)}-feature LayerNorm/GELU ResNet | "
        f"context_dim={store.tabular_dim}", flush=True,
    )

    before = evaluate(model, loaders["validation"], device, store)
    print(
        "Frozen experts before fusion | "
        f"{base.text('GNN', before['gnn'])} | "
        f"{base.text('Tabular', before['tabular'])}", flush=True,
    )
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    output = {
        "model": "adaptive_fusion_panel_expert_fusion_v4",
        "dataset": "Dataset_29l_ob WindowSamples_spatial_clean_721_trimmed",
        "split": {"mode": "spatial point holdout", "train": "70%", "validation": "20%", "test": "10%"},
        "metadata": {
            "train_rows": int(len(split_indices["train"])),
            "seed": 42,
            "training_strategy": "load and evaluate retained v4 checkpoint",
            "expert_checkpoint": str(V4_CHECKPOINT),
            "sampling": "original v4 training distribution",
            "loss": "0.72 MAE + 0.28 MSE",
            "epochs": {},
        },
        "metrics": {},
    }
    for split in ("train", "validation", "test"):
        result = evaluate(model, loaders[split], device, store)
        output["metrics"][split] = result["final"]
        output[f"{split}_details"] = result
        print(
            f"{split:>10} | {base.text('AdaptiveFusion', result['final'])} | "
            f"{base.text('GNN-only', result['gnn'])} | "
            f"{base.text('Tabular-only', result['tabular'])} | Share={result['share']:.3f}",
            flush=True,
        )
        value = result["gnn" if graph_only else "final"]
        print(
            f"{split:>10} | RMSE={value['rmse']:.4f} | "
            f"MAE={value['mae']:.4f} | R2={value['r2']:.4f}", flush=True,
        )
        for region, value in result["regions"].items():
            print(f"{split:>10} | Biome_{region + 1} | {base.text('', value)}", flush=True)



if __name__ == "__main__":
    main()
