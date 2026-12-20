"""Shared baseline neural operator architectures for parameter-matched benchmarks."""
from __future__ import annotations

import itertools
import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


set_seed(42)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def prod(values):
    out = 1
    for value in values:
        out *= int(value)
    return out


def init_module_weights(module):
    for layer in module.modules():
        if isinstance(
            layer,
            (
                nn.Linear,
                nn.Conv1d,
                nn.Conv2d,
                nn.Conv3d,
            ),
        ):
            nn.init.xavier_normal_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)


def conv_nd(ndim):
    if ndim == 1:
        return nn.Conv1d
    if ndim == 2:
        return nn.Conv2d
    if ndim == 3:
        return nn.Conv3d
    raise ValueError(f"Unsupported ndim={ndim}")


def adaptive_avg_pool_nd(ndim, output_size):
    if ndim == 1:
        return nn.AdaptiveAvgPool1d(output_size)
    if ndim == 2:
        return nn.AdaptiveAvgPool2d((output_size, output_size))
    if ndim == 3:
        return nn.AdaptiveAvgPool3d((output_size, output_size, output_size))
    raise ValueError(f"Unsupported ndim={ndim}")


def circular_pad(x, radius=1):
    ndim = x.dim() - 2
    pad = tuple([radius, radius] * ndim)
    return F.pad(x, pad, mode="circular")


def make_grid(batch_size, spatial_shape, device):
    axes = [
        torch.linspace(0.0, 1.0, int(n), device=device)
        for n in spatial_shape
    ]
    mesh = torch.meshgrid(*axes, indexing="ij")
    grid = torch.stack(mesh, dim=0).unsqueeze(0)
    return grid.repeat(batch_size, 1, *([1] * len(spatial_shape)))


def make_coords(spatial_shape, device):
    axes = [
        torch.linspace(0.0, 1.0, int(n), device=device)
        for n in spatial_shape
    ]
    mesh = torch.meshgrid(*axes, indexing="ij")
    coords = torch.stack([m.reshape(-1) for m in mesh], dim=1)
    return coords


class GlobalMLP(nn.Module):
    def __init__(self, in_channels, out_channels, spatial_shape, hidden, depth=3):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.spatial_shape = tuple(int(v) for v in spatial_shape)
        in_dim = in_channels * prod(self.spatial_shape)
        out_dim = out_channels * prod(self.spatial_shape)
        layers = []
        dim = in_dim
        for _ in range(max(depth - 1, 1)):
            layers += [nn.Linear(dim, hidden), nn.SiLU()]
            dim = hidden
        layers.append(nn.Linear(dim, out_dim))
        self.net = nn.Sequential(*layers)
        init_module_weights(self)

    def forward(self, x):
        if tuple(x.shape[2:]) != self.spatial_shape:
            raise ValueError(
                f"GlobalMLP expects spatial shape {self.spatial_shape}, "
                f"got {tuple(x.shape[2:])}"
            )
        b = x.shape[0]
        out = self.net(x.reshape(b, -1))
        return out.view(b, self.out_channels, *self.spatial_shape)


class LocalPatchMLP(nn.Module):
    def __init__(self, in_channels, out_channels, hidden, ndim, depth=3, radius=1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.ndim = ndim
        self.radius = radius
        values = list(range(-radius, radius + 1))
        self.offsets = list(itertools.product(values, repeat=ndim))
        self.local_dim = in_channels * len(self.offsets)

        layers = [nn.Linear(self.local_dim, hidden), nn.SiLU()]
        for _ in range(max(depth - 2, 0)):
            layers += [nn.Linear(hidden, hidden), nn.SiLU()]
        layers.append(nn.Linear(hidden, out_channels))
        self.net = nn.Sequential(*layers)
        init_module_weights(self)

    def forward(self, x):
        dims = tuple(range(2, 2 + self.ndim))
        patches = [
            torch.roll(x, shifts=offset, dims=dims)
            for offset in self.offsets
        ]
        patch = torch.cat(patches, dim=1)
        b, _, *shape = patch.shape
        local = patch.permute(0, *range(2, 2 + self.ndim), 1).reshape(
            -1, self.local_dim
        )
        out = self.net(local)
        out = out.view(b, *shape, self.out_channels)
        return out.permute(0, self.ndim + 1, *range(1, self.ndim + 1)).contiguous()


class ConvNetND(nn.Module):
    def __init__(self, in_channels, out_channels, hidden, ndim, depth=4):
        super().__init__()
        Conv = conv_nd(ndim)
        self.ndim = ndim
        layers = []
        c_in = in_channels
        for _ in range(max(depth - 1, 1)):
            layers += [Conv(c_in, hidden, kernel_size=3, padding=0), nn.SiLU()]
            c_in = hidden
        layers.append(Conv(c_in, out_channels, kernel_size=1))
        self.layers = nn.ModuleList(layers)
        init_module_weights(self)

    def forward(self, x):
        out = x
        for layer in self.layers:
            if isinstance(layer, (nn.Conv1d, nn.Conv2d, nn.Conv3d)) and layer.kernel_size != (1,) * self.ndim:
                out = circular_pad(out, 1)
            out = layer(out)
        return out


class CNONetND(nn.Module):
    def __init__(self, in_channels, out_channels, hidden, ndim, depth=4, use_grid=True):
        super().__init__()
        self.ndim = ndim
        self.use_grid = use_grid
        Conv = conv_nd(ndim)
        c_in = in_channels + (ndim if use_grid else 0)
        self.lift = Conv(c_in, hidden, kernel_size=1)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    Conv(hidden, hidden, kernel_size=3, padding=0),
                    nn.SiLU(),
                    Conv(hidden, hidden, kernel_size=3, padding=0),
                )
                for _ in range(depth)
            ]
        )
        self.proj = Conv(hidden, out_channels, kernel_size=1)
        init_module_weights(self)

    def forward(self, x):
        if self.use_grid:
            grid = make_grid(x.shape[0], x.shape[2:], x.device)
            x = torch.cat([x, grid], dim=1)
        h = self.lift(x)
        for block in self.blocks:
            y = circular_pad(h, 1)
            y = block[0](y)
            y = block[1](y)
            y = circular_pad(y, 1)
            y = block[2](y)
            h = F.silu(h + y)
        return self.proj(h)


class SpectralConvND(nn.Module):
    def __init__(self, in_channels, out_channels, modes, ndim):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.ndim = ndim
        if isinstance(modes, int):
            modes = (modes,) * ndim
        self.modes = tuple(int(m) for m in modes)
        scale = 1.0 / max(1, in_channels * out_channels)
        weight_shape = (in_channels, out_channels, *self.modes)
        self.weight = nn.Parameter(
            scale * torch.randn(*weight_shape, dtype=torch.cfloat)
        )

    def forward(self, x):
        spatial_shape = tuple(x.shape[2:])
        x_ft = torch.fft.rfftn(x, dim=tuple(range(2, 2 + self.ndim)))
        out_shape = (x.shape[0], self.out_channels, *x_ft.shape[2:])
        out_ft = torch.zeros(out_shape, dtype=torch.cfloat, device=x.device)
        slices = tuple(
            slice(0, min(self.modes[i], x_ft.shape[2 + i]))
            for i in range(self.ndim)
        )
        x_low = x_ft[(slice(None), slice(None), *slices)]
        w_low = self.weight[
            (slice(None), slice(None), *tuple(slice(0, s.stop) for s in slices))
        ]
        out_ft[(slice(None), slice(None), *slices)] = torch.einsum(
            "bc...,co...->bo...", x_low, w_low
        )
        return torch.fft.irfftn(
            out_ft,
            s=spatial_shape,
            dim=tuple(range(2, 2 + self.ndim)),
        )


class FNONetND(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        hidden,
        ndim,
        modes=8,
        depth=4,
        use_grid=True,
    ):
        super().__init__()
        self.ndim = ndim
        self.use_grid = use_grid
        Conv = conv_nd(ndim)
        c_in = in_channels + (ndim if use_grid else 0)
        self.lift = Conv(c_in, hidden, kernel_size=1)
        self.spectral = nn.ModuleList(
            [SpectralConvND(hidden, hidden, modes=modes, ndim=ndim) for _ in range(depth)]
        )
        self.pointwise = nn.ModuleList(
            [Conv(hidden, hidden, kernel_size=1) for _ in range(depth)]
        )
        self.proj = nn.Sequential(
            Conv(hidden, hidden, kernel_size=1),
            nn.SiLU(),
            Conv(hidden, out_channels, kernel_size=1),
        )
        init_module_weights(self)

    def forward(self, x):
        if self.use_grid:
            x = torch.cat([x, make_grid(x.shape[0], x.shape[2:], x.device)], dim=1)
        h = self.lift(x)
        for spec, pw in zip(self.spectral, self.pointwise):
            h = F.silu(spec(h) + pw(h))
        return self.proj(h)


class GraphMessageLayerND(nn.Module):
    def __init__(self, channels, ndim, message_hidden):
        super().__init__()
        self.ndim = ndim
        self.offsets = []
        for axis in range(ndim):
            for sign in (-1, 1):
                offset = [0] * ndim
                offset[axis] = sign
                self.offsets.append(tuple(offset))
        Conv = conv_nd(ndim)
        self.msg = nn.Sequential(
            Conv(2 * channels + ndim, message_hidden, kernel_size=1),
            nn.SiLU(),
            Conv(message_hidden, channels, kernel_size=1),
        )
        self.update = nn.Sequential(
            Conv(2 * channels, message_hidden, kernel_size=1),
            nn.SiLU(),
            Conv(message_hidden, channels, kernel_size=1),
        )
        init_module_weights(self)

    def forward(self, h):
        dims = tuple(range(2, 2 + self.ndim))
        messages = []
        for offset in self.offsets:
            neigh = torch.roll(h, shifts=offset, dims=dims)
            direction = torch.tensor(offset, device=h.device, dtype=h.dtype).view(
                1, self.ndim, *([1] * self.ndim)
            )
            direction = direction.repeat(h.shape[0], 1, *h.shape[2:])
            messages.append(self.msg(torch.cat([h, neigh, direction], dim=1)))
        agg = torch.stack(messages, dim=0).mean(dim=0)
        return F.silu(h + self.update(torch.cat([h, agg], dim=1)))


class GNONetND(nn.Module):
    def __init__(self, in_channels, out_channels, hidden, ndim, layers=3):
        super().__init__()
        Conv = conv_nd(ndim)
        self.lift = Conv(in_channels, hidden, kernel_size=1)
        self.layers = nn.ModuleList(
            [GraphMessageLayerND(hidden, ndim, hidden) for _ in range(layers)]
        )
        self.proj = Conv(hidden, out_channels, kernel_size=1)
        init_module_weights(self)

    def forward(self, x):
        h = self.lift(x)
        for layer in self.layers:
            h = layer(h)
        return self.proj(h)


class DeepONetND(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        spatial_shape,
        hidden,
        ndim,
        p=None,
        trunk_depth=4,
    ):
        super().__init__()
        self.out_channels = out_channels
        self.spatial_shape = tuple(int(v) for v in spatial_shape)
        self.ndim = ndim
        self.p = int(p or hidden)
        branch_in = in_channels * prod(self.spatial_shape)
        self.branch = nn.Sequential(
            nn.Linear(branch_in, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_channels * self.p),
        )
        trunk_layers = [nn.Linear(ndim, hidden), nn.SiLU()]
        for _ in range(max(trunk_depth - 1, 0)):
            trunk_layers += [nn.Linear(hidden, hidden), nn.SiLU()]
        trunk_layers.append(nn.Linear(hidden, self.p))
        self.trunk = nn.Sequential(*trunk_layers)
        self.bias = nn.Parameter(torch.zeros(out_channels))
        init_module_weights(self)

    def forward(self, x):
        if tuple(x.shape[2:]) != self.spatial_shape:
            raise ValueError(
                f"DeepONet expects spatial shape {self.spatial_shape}, "
                f"got {tuple(x.shape[2:])}"
            )
        b = x.shape[0]
        branch = self.branch(x.reshape(b, -1)).view(b, self.out_channels, self.p)
        coords = make_coords(self.spatial_shape, x.device)
        trunk = self.trunk(coords)
        out = torch.einsum("bcp,np->bcn", branch, trunk)
        out = out + self.bias.view(1, self.out_channels, 1)
        return out.view(b, self.out_channels, *self.spatial_shape)


def build_model(
    method,
    in_channels,
    out_channels,
    spatial_shape,
    hidden,
    ndim,
    modes=8,
    depth=4,
):
    key = method.lower()
    if key == "mlp":
        return GlobalMLP(in_channels, out_channels, spatial_shape, hidden, depth=3)
    if key == "mlpconv":
        return LocalPatchMLP(in_channels, out_channels, hidden, ndim, depth=3)
    if key == "cnn":
        return ConvNetND(in_channels, out_channels, hidden, ndim, depth=depth)
    if key in {"oneshot", "oneshotpde"}:
        return LocalPatchMLP(in_channels, out_channels, hidden, ndim, depth=4)
    if key == "fno":
        return FNONetND(
            in_channels,
            out_channels,
            hidden,
            ndim,
            modes=modes,
            depth=depth,
            use_grid=True,
        )
    if key == "cno":
        return CNONetND(
            in_channels,
            out_channels,
            hidden,
            ndim,
            depth=depth,
            use_grid=True,
        )
    if key == "gno":
        return GNONetND(in_channels, out_channels, hidden, ndim, layers=3)
    if key == "deeponet":
        return DeepONetND(
            in_channels,
            out_channels,
            spatial_shape,
            hidden,
            ndim,
            p=hidden,
            trunk_depth=4,
        )
    raise ValueError(f"Unknown method: {method}")
