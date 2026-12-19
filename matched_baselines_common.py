"""Parameter-matched neural operator building blocks shared across LGNO benchmarks."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def real_dof(model: nn.Module) -> int:
    """Count total real degrees of freedom (complex parameters count as 2)."""
    return int(sum(p.numel() * (2 if torch.is_complex(p) else 1) for p in model.parameters()))


def circular_pad_nd(x: torch.Tensor, radius: int = 1) -> torch.Tensor:
    ndim = x.dim() - 2
    return F.pad(x, (radius, radius) * ndim, mode="circular")


class SpectralConvND(nn.Module):
    def __init__(self, ch: int, modes: int, ndim: int):
        super().__init__()
        self.ndim = ndim
        self.modes = (modes,) * ndim
        scale = 1.0 / max(1, ch * ch)
        self.weight_re = nn.Parameter(torch.randn(ch, ch, *self.modes) * scale)
        self.weight_im = nn.Parameter(torch.randn(ch, ch, *self.modes) * scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sp = x.shape[2:]
        dims = tuple(range(2, 2 + self.ndim))
        xf = torch.fft.rfftn(x, dim=dims)
        out = torch.zeros_like(xf)
        sl = tuple(slice(0, min(self.modes[i], xf.shape[2 + i])) for i in range(self.ndim))
        w = torch.complex(self.weight_re, self.weight_im)
        wl = w[(slice(None), slice(None), *tuple(slice(0, s.stop) for s in sl))]
        out[(slice(None), slice(None), *sl)] = torch.einsum(
            "bc...,co...->bo...", xf[(slice(None), slice(None), *sl)], wl
        )
        return torch.fft.irfftn(out, s=sp, dim=dims)


class MatchedFNO(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        hidden: int,
        modes: int,
        depth: int,
        ndim: int,
        use_grid: bool = False,
    ):
        super().__init__()
        Conv = nn.Conv1d if ndim == 1 else nn.Conv2d
        self.ndim = ndim
        self.use_grid = use_grid
        cin = in_ch + (ndim if use_grid else 0)
        self.lift = Conv(cin, hidden, 1)
        self.specs = nn.ModuleList([SpectralConvND(hidden, modes, ndim) for _ in range(depth)])
        self.pws = nn.ModuleList([Conv(hidden, hidden, 1) for _ in range(depth)])
        self.proj = Conv(hidden, out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_grid:
            axes = [torch.linspace(0.0, 1.0, int(n), device=x.device, dtype=x.dtype) for n in x.shape[2:]]
            mesh = torch.meshgrid(*axes, indexing="ij")
            g = torch.stack(mesh, dim=0).unsqueeze(0).repeat(x.shape[0], 1, *([1] * self.ndim))
            x = torch.cat([x, g], dim=1)
        h = self.lift(x)
        for i, (s, w) in enumerate(zip(self.specs, self.pws)):
            h = s(h) + w(h)
            if i < len(self.specs) - 1:
                h = F.silu(h)
        return self.proj(h)


class MatchedCNO(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, hidden: int, depth: int, ndim: int):
        super().__init__()
        Conv = nn.Conv1d if ndim == 1 else nn.Conv2d
        self.lift = Conv(in_ch, hidden, 1)
        self.blocks = nn.ModuleList([
            nn.ModuleList([Conv(hidden, hidden, 3, padding=0), Conv(hidden, hidden, 3, padding=0)])
            for _ in range(depth)
        ])
        self.proj = Conv(hidden, out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.lift(x)
        for c1, c2 in self.blocks:
            y = F.silu(c1(circular_pad_nd(h, 1)))
            y = c2(circular_pad_nd(y, 1))
            h = F.silu(h + y)
        return self.proj(h)


class MatchedGNO(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, hidden: int, layers: int, ndim: int):
        super().__init__()
        Conv = nn.Conv1d if ndim == 1 else nn.Conv2d
        self.ndim = ndim
        self.offsets = []
        for ax in range(ndim):
            for sgn in (-1, 1):
                off = [0] * ndim
                off[ax] = sgn
                self.offsets.append(tuple(off))
        self.lift = Conv(in_ch, hidden, 1)
        self.msgs = nn.ModuleList([
            nn.Sequential(Conv(2 * hidden + ndim, hidden, 1), nn.SiLU(), Conv(hidden, hidden, 1))
            for _ in range(layers)
        ])
        self.upds = nn.ModuleList([
            nn.Sequential(Conv(2 * hidden, hidden, 1), nn.SiLU(), Conv(hidden, hidden, 1))
            for _ in range(layers)
        ])
        self.proj = Conv(hidden, out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.lift(x)
        dims = tuple(range(2, 2 + self.ndim))
        for msg, upd in zip(self.msgs, self.upds):
            ms = []
            for off in self.offsets:
                neigh = torch.roll(h, shifts=off, dims=dims)
                d = torch.tensor(off, device=h.device, dtype=h.dtype).view(
                    1, self.ndim, *([1] * self.ndim)
                ).expand(h.shape[0], self.ndim, *h.shape[2:])
                ms.append(msg(torch.cat([h, neigh, d], dim=1)))
            agg = torch.stack(ms, dim=0).mean(dim=0)
            h = F.silu(h + upd(torch.cat([h, agg], dim=1)))
        return self.proj(h)


class MatchedDeepONet(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        pool_size: int,
        hidden: int,
        p: int,
        trunk_depth: int,
        ndim: int,
    ):
        super().__init__()
        self.ndim = ndim
        self.out_ch = out_ch
        self.p = p
        self.pool = (
            nn.AdaptiveAvgPool1d(pool_size)
            if ndim == 1
            else nn.AdaptiveAvgPool2d((pool_size, pool_size))
        )
        b_in = in_ch * (pool_size ** ndim)
        self.branch = nn.Sequential(
            nn.Linear(b_in, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, out_ch * p),
        )
        tl = [nn.Linear(ndim, hidden), nn.SiLU()]
        for _ in range(max(trunk_depth - 1, 0)):
            tl += [nn.Linear(hidden, hidden), nn.SiLU()]
        tl.append(nn.Linear(hidden, p))
        self.trunk = nn.Sequential(*tl)
        self.bias = nn.Parameter(torch.zeros(out_ch))

    def forward_at_coords(self, x: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        feat = self.pool(x).reshape(b, -1)
        br = self.branch(feat).view(b, self.out_ch, self.p)
        tr = self.trunk(coords)
        return torch.einsum("bcp,np->bcn", br, tr) + self.bias.view(1, self.out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        axes = [torch.arange(n, device=x.device, dtype=x.dtype) / n for n in x.shape[2:]]
        mesh = torch.meshgrid(*axes, indexing="ij")
        coords = torch.stack([m.reshape(-1) for m in mesh], dim=1)
        out = self.forward_at_coords(x, coords)
        return out.view(x.shape[0], self.out_ch, *x.shape[2:])


def extract_patches(x: torch.Tensor, ndim: int) -> torch.Tensor:
    """Extract periodic 3-pt (1D) or 5-pt (2D) local stencils as trailing channel dim."""
    if ndim == 1:
        p = torch.cat([torch.roll(x, 1, -1), x, torch.roll(x, -1, -1)], dim=1)
        return p.transpose(1, 2)
    p = torch.cat([
        x,
        torch.roll(x, 1, -2),
        torch.roll(x, -1, -2),
        torch.roll(x, 1, -1),
        torch.roll(x, -1, -1),
    ], dim=1)
    return p.permute(0, 2, 3, 1)


class MatchedLOINN(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, hidden: int, ndim: int):
        super().__init__()
        self.ndim = ndim
        pts = 3 if ndim == 1 else 5
        self.net = nn.Sequential(
            nn.Linear(in_ch * pts, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, out_ch),
        )

    def patches(self, x: torch.Tensor) -> torch.Tensor:
        return extract_patches(x, self.ndim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.net(self.patches(x))
        if self.ndim == 1:
            return y.transpose(1, 2)
        return y.permute(0, 3, 1, 2)


class MatchedLGNO(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, hidden: int, ndim: int):
        super().__init__()
        assert in_ch == 1 and out_ch == 1
        self.ndim = ndim
        pts = 3 if ndim == 1 else 5
        self.net = nn.Sequential(
            nn.Linear(pts, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, pts),
        )

    def forward_patch(self, z: torch.Tensor) -> torch.Tensor:
        return (self.net(z) * z).sum(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_patch(extract_patches(x, self.ndim)).unsqueeze(1)


class MatchedMLP(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, hidden: int, ndim: int):
        super().__init__()
        assert in_ch == 1 and out_ch == 1
        self.ndim = ndim
        pts = 3 if ndim == 1 else 5
        self.net = nn.Sequential(
            nn.Linear(pts, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward_patch(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_patch(extract_patches(x, self.ndim)).unsqueeze(1)
