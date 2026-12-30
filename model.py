"""
Ship a Model: From a Trained PyTorch Network to a Monitored Service

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - set_seed
# ---- provided: the delivery data (do not edit)
import numpy as np

FEATURES = ["distance_km", "items", "hour", "driver_rating", "traffic_index", "rain"]


def load_deliveries(n=2400, seed=11, winter=0.0):
    """Past deliveries: six numbers per order, and 1 if it arrived late, 0 if on time.

    winter between 0 and 1 makes traffic heavier and rain more common, and rain matters more,
    the way it does in a winter month.
    """
    rs = np.random.RandomState(seed)
    distance = rs.gamma(2.0, 2.5, size=n)
    items = rs.randint(1, 12, size=n).astype(float)
    hour = rs.randint(8, 23, size=n).astype(float)
    rating = np.clip(rs.normal(4.6, 0.3, size=n), 1.0, 5.0)
    traffic = np.clip(rs.normal(0.4 + 0.3 * winter, 0.2, size=n), 0.0, 2.0)
    rain = (rs.rand(n) < 0.15 + 0.35 * winter).astype(float)
    rush = ((hour >= 17) & (hour <= 19)).astype(float)
    z = (
        -3.4
        + 0.28 * distance
        + 0.06 * items
        + 1.4 * rush
        + 2.0 * traffic
        + (0.6 + 2.4 * winter) * rain
        - 1.2 * (rating - 4.6)
    )
    late = (rs.rand(n) < 1.0 / (1.0 + np.exp(-z))).astype(np.int64)
    X = np.column_stack([distance, items, hour, rating, traffic, rain]).astype(np.float32)
    return X, late


# ---- end provided


import random

import torch


def set_seed(seed: int):
    """Seed Python's random, NumPy and PyTorch."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

# Step 2 - make_loader
import torch
from numpy.typing import NDArray
from torch.utils.data import DataLoader, TensorDataset


def make_loader(X: NDArray, y: NDArray, batch_size: int = 64, seed: int = 0, shuffle: bool = True):
    """DataLoader over float32 X and int64 y, shuffled by its own seeded generator."""

    dataset = TensorDataset(
        torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y, dtype=torch.int64)
    )
    return DataLoader(dataset, batch_size, shuffle, generator=torch.Generator().manual_seed(seed))

# Step 3 - DeliveryNet
import torch
from torch import Tensor, nn


class DeliveryNet(nn.Module):
    """MLP that standardizes raw inputs with stored mean/std buffers and returns 2 logits."""

    def __init__(self, mean: NDArray, std: NDArray, hidden: int = 32):
        super().__init__()

        self.register_buffer('mean', torch.as_tensor(mean, dtype=torch.float32).clone())
        self.register_buffer('std', torch.as_tensor(std, dtype=torch.float32).clone())

        self.layers = nn.Sequential(
            nn.Linear(len(mean), hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.layers((x - self.mean) / self.std)

# Step 4 - train_model
import numpy as np
import torch
from torch import nn


def train_model(
    X: NDArray,
    y: NDArray,
    seed: int = 0,
    epochs: int = 8,
    lr: float = 1e-2,
    batch_size: int = 64,
    hidden: int = 32,
):
    """Seeded training of a DeliveryNet; returns (model, per-epoch mean losses)."""

    set_seed(seed)

    mean = X.mean(axis=0)
    std = np.maximum(X.std(axis=0), 1e-6)

    m = DeliveryNet(mean, std, hidden)

    dataloader = make_loader(X, y, batch_size, seed)

    opt = torch.optim.Adam(m.parameters(), lr)
    loss_fn = nn.CrossEntropyLoss()

    epoch_losses = []
    for _ in range(epochs):
        sum_loss = 0.0
        for x, y in dataloader:
            opt.zero_grad()
            loss = loss_fn(m(x), y)
            sum_loss += loss.item()
            loss.backward()
            opt.step()
        epoch_losses.append(sum_loss / len(dataloader))

    return m, epoch_losses

# Step 5 - predict_proba
import numpy as np
import torch


@torch.inference_mode()
def predict_proba(model: DeliveryNet, X: NDArray):
    """Probability of class 1 for each row, as a NumPy array, in eval mode without gradients."""

    model.eval()

    x = torch.as_tensor(X, dtype=torch.float32)

    return torch.softmax(model(x), dim=-1)[:, 1].numpy()

# Step 6 - validate_request
def check(payload: dict[str, int | float], k: str, if_whole_number: bool, lo: int, hi: int):
    if k not in payload:
        return f'missing: {k}'

    v = payload[k]
    del payload[k]

    if v is None:
        return f'missing: {k}'

    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return f'not a number: {k}'

    if if_whole_number and not v.is_integer():
        return f'not a whole number: {k}'

    if not lo <= v <= hi:
        return f'out of range: {k}'

    return float(v)


def validate_request(payload: dict[str, int | float]):
    """(row, []) for a valid request, (None, errors) otherwise."""

    row = []
    errors = []

    for args in (
        ('distance_km', False, 0, 100),
        ('items', True, 1, 50),
        ('hour', True, 0, 23),
        ('driver_rating', False, 1, 5),
        ('traffic_index', False, 0, 2),
        ('rain', True, 0, 1),
    ):
        res = check(payload, *args)
        if isinstance(res, str):
            errors.append(res)
            row = None
        elif row is not None:
            row.append(res)

    if not payload:
        return row, errors

    for k in sorted(payload):
        errors.append(f'unknown field: {k}')

    return None, errors

# Step 7 - save_artifact
import io

import torch


def save_artifact(model: DeliveryNet, metadata: dict):
    """Bytes holding the state dict, the hidden width and the metadata."""

    buffer = io.BytesIO()
    torch.save(
        {
            'state_dict': model.state_dict(),
            'hidden': model.layers[0].out_features,
            'metadata': metadata,
        },
        buffer,
    )
    return buffer.getvalue()

# Step 8 - load_artifact
import io

import torch


def load_artifact(blob: bytes):
    """Rebuild a DeliveryNet from save_artifact bytes; return (model in eval mode, metadata)."""

    payload = torch.load(io.BytesIO(blob), weights_only=True)

    state_dict = payload['state_dict']
    hidden = payload['hidden']
    metadata = payload['metadata']

    m = DeliveryNet(state_dict['mean'], state_dict['std'], hidden).eval()
    m.load_state_dict(state_dict)

    return m, metadata

# Step 9 - export_model
import io

import torch


@torch.inference_mode()
def export_model(model: DeliveryNet, example_input: NDArray):
    """Trace the model in eval mode and return TorchScript bytes."""

    model.eval()
    buffer = io.BytesIO()
    torch.jit.save(torch.jit.trace(model, example_input), buffer)
    return buffer.getvalue()

# Step 10 - batch_predict
import numpy as np
import torch


@torch.inference_mode()
def batch_predict(model: DeliveryNet, rows: list[list[float]], max_batch: int = 32):
    """(probs in request order, number of forward passes), chunks of at most max_batch."""

    model.eval()

    probs = []
    calls = 0
    for i in range(0, len(rows), max_batch):
        probs += torch.softmax(model(torch.as_tensor(rows[i : i + max_batch])), dim=-1)[
            :, 1
        ].tolist()
        calls += 1
    return probs, calls

# Step 11 - quantize_weights
import copy

import torch
from torch import nn


@torch.no_grad()
def quantize_weights(model: DeliveryNet, bits: int = 8):
    """Copy of model with per-row symmetric fake-quantized Linear weights, and its size report."""

    L = 2 ** (bits - 1) - 1

    m = copy.deepcopy(model)
    weights = 0
    biases = 0
    rows = 0

    for layer in m.modules():
        if isinstance(layer, nn.Linear):
            w = layer.weight
            s = w.abs().amax(dim=1, keepdim=True) / L
            s = torch.where(s == 0, 1, s)
            w.copy_(torch.clamp(torch.round(w / s), -L, L) * s)

            weights += w.numel()
            rows += layer.out_features
            if layer.bias is not None:
                biases += layer.bias.numel()

    float_bytes = 4 * (weights + biases)
    quantized_bytes = weights * bits // 8 + 4 * (biases + rows)
    ratio = round(float_bytes / quantized_bytes, 2)

    return m, {
        'float_bytes': float_bytes,
        'quantized_bytes': quantized_bytes,
        'ratio': ratio,
    }

# Step 12 - drift_report
import numpy as np


def drift_report(reference, live, names, bins=10, threshold=0.2):
    """PSI per column and the columns above threshold."""
    pass

# Step 13 - shadow_compare (not yet solved)
# TODO: implement

