"""RiskDepth: risk-selective state space scanning with window attention
for monocular depth and obstacle avoidance on consumer drones.

Reference implementation accompanying the manuscript draft
"Risk-Selective State Space Scanning With Window Attention for Monocular
Depth and Obstacle Avoidance on Consumer Drones"
(IEEE Transactions on Consumer Electronics draft, 2026-12-13).

Core components, following the paper:
  * Collision-risk router: per token, a soft assignment over K risk bands
    from apparent motion, texture, and a coarse depth prior; the expected
    band coordinate s_t conditions the selective scan.
  * Selective state space scan (diagonal A, zero-order-hold discretization)
    run in four directions; near / fast-approaching / thin-structure tokens
    get a larger step size Delta (short memory, local exactness), distant
    smooth regions a smaller Delta (long context transport).
  * Window attention resolving thin structures inside local windows.
  * Learned gate fusing scan and attention outputs.
  * Temporal state exchange: ego-motion-compensated previous obstacle state
    injected through a zero-initialized scalar gamma.
  * Heads for inverse depth, uncertainty, and a near-field risk map.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class BandRouter(nn.Module):
    """Soft assignment over K bands -> expected band coordinate s in [0, 1]."""

    def __init__(self, dim: int, cond_dim: int, num_bands: int = 8):
        super().__init__()
        self.num_bands = num_bands
        self.net = nn.Sequential(
            nn.Linear(dim + cond_dim, dim), nn.SiLU(), nn.Linear(dim, num_bands)
        )
        self.register_buffer("centers", torch.linspace(0.0, 1.0, num_bands))

    def forward(self, x: torch.Tensor, cond: torch.Tensor):
        """x: (B, L, D), cond: (B, L, cond_dim) -> pi (B, L, K), s (B, L)."""
        pi = F.softmax(self.net(torch.cat([x, cond], dim=-1)), dim=-1)
        s = pi @ self.centers
        return pi, s


class SelectiveScan1D(nn.Module):
    """Input-dependent (Mamba-style) selective scan over one sequence.

    Delta_t, B_t, C_t are functions of the token and of the router
    coordinate s_t: larger s (foveal / high texture) -> larger Delta.
    """

    def __init__(self, dim: int, state_dim: int = 16, delta_scale: float = 2.0):
        super().__init__()
        self.dim = dim
        self.state_dim = state_dim
        self.delta_scale = delta_scale
        # Diagonal A with negative entries, parameterized in log space.
        a = torch.arange(1, state_dim + 1, dtype=torch.float32)
        self.A_log = nn.Parameter(torch.log(a).repeat(dim, 1))
        self.D = nn.Parameter(torch.ones(dim))
        self.in_proj = nn.Linear(dim, dim)
        self.dt_proj = nn.Linear(dim, dim)
        self.B_proj = nn.Linear(dim, state_dim)
        self.C_proj = nn.Linear(dim, state_dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, s: torch.Tensor):
        """x: (B, L, D), s: (B, L) in [0, 1]. Returns y (B, L, D), state (B, D, N)."""
        bsz, length, dim = x.shape
        u = F.silu(self.in_proj(x))
        # Step size: base term from token, warped by router coordinate.
        delta = F.softplus(self.dt_proj(x) + self.delta_scale * (s.unsqueeze(-1) - 0.5))
        delta = delta.clamp(max=2.0)  # numerical safety for the recurrence
        B = self.B_proj(x)  # (B, L, N)
        C = self.C_proj(x)  # (B, L, N)
        A = -torch.exp(self.A_log)  # (D, N), negative
        h = torch.zeros(bsz, dim, self.state_dim, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(length):
            dt = delta[:, t]  # (B, D)
            dA = torch.exp(dt.unsqueeze(-1) * A.unsqueeze(0))  # (B, D, N)
            dB_u = (dt * u[:, t]).unsqueeze(-1) * B[:, t].unsqueeze(1)  # (B, D, N)
            h = dA * h + dB_u
            y = (h * C[:, t].unsqueeze(1)).sum(dim=-1) + self.D * u[:, t]
            ys.append(y)
        return self.out_proj(torch.stack(ys, dim=1)), h


class FourDirectionScan(nn.Module):
    """2-D selective scan: row-major, column-major, and both reversed."""

    def __init__(self, dim: int, state_dim: int = 16):
        super().__init__()
        self.scans = nn.ModuleList(SelectiveScan1D(dim, state_dim) for _ in range(4))
        self.merge = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, s: torch.Tensor):
        """x: (B, H, W, D), s: (B, H, W) -> y (B, H, W, D), state summary (B, D)."""
        bsz, hgt, wid, dim = x.shape
        seqs = [
            (x.reshape(bsz, hgt * wid, dim), s.reshape(bsz, hgt * wid), "row"),
            (x.transpose(1, 2).reshape(bsz, hgt * wid, dim),
             s.transpose(1, 2).reshape(bsz, hgt * wid), "col"),
        ]
        outs, states = [], []
        for i, (seq, s_seq, kind) in enumerate(seqs):
            for rev in (False, True):
                inp = seq.flip(1) if rev else seq
                s_inp = s_seq.flip(1) if rev else s_seq
                y, state = self.scans[2 * i + int(rev)](inp, s_inp)
                if rev:
                    y = y.flip(1)
                y = y.reshape(bsz, hgt, wid, dim) if kind == "row" else \
                    y.reshape(bsz, wid, hgt, dim).transpose(1, 2)
                outs.append(y)
                states.append(state.mean(dim=-1))  # (B, D) compressed summary
        y = self.merge(sum(outs) / len(outs))
        return y, torch.stack(states).mean(dim=0)


class TileAttention(nn.Module):
    """Multi-head self-attention inside non-overlapping w x w tiles."""

    def __init__(self, dim: int, tile: int = 4, num_heads: int = 4):
        super().__init__()
        self.tile = tile
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)

    def forward(self, x: torch.Tensor):
        """x: (B, H, W, D); H and W must be divisible by the tile size."""
        bsz, hgt, wid, dim = x.shape
        t = self.tile
        assert hgt % t == 0 and wid % t == 0, "H, W must be divisible by tile size"
        tiles = x.reshape(bsz, hgt // t, t, wid // t, t, dim)
        tiles = tiles.permute(0, 1, 3, 2, 4, 5).reshape(-1, t * t, dim)
        out, _ = self.attn(tiles, tiles, tiles, need_weights=False)
        out = out.reshape(bsz, hgt // t, wid // t, t, t, dim)
        return out.permute(0, 1, 3, 2, 4, 5).reshape(bsz, hgt, wid, dim)


class RiskDepthBlock(nn.Module):
    def __init__(self, dim: int, state_dim: int = 16, tile: int = 4,
                 num_bands: int = 8, cond_dim: int = 3):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.router = BandRouter(dim, cond_dim, num_bands)
        self.scan = FourDirectionScan(dim, state_dim)
        self.tile_attn = TileAttention(dim, tile)
        self.gate = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 4 * dim), nn.SiLU(),
                                 nn.Linear(4 * dim, dim))
        # Temporal state exchange: zero-init gamma keeps the baseline topology
        # at initialization, as in the paper.
        self.gamma = nn.Parameter(torch.zeros(1))
        self.state_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor,
                prev_state: torch.Tensor | None = None):
        """x: (B, H, W, D), cond: (B, H, W, cond_dim), prev_state: (B, D)."""
        bsz, hgt, wid, dim = x.shape
        if prev_state is not None:
            x = x + self.gamma * self.state_proj(prev_state).view(bsz, 1, 1, dim)
        xn = self.norm1(x)
        _, s = self.router(xn.reshape(bsz, hgt * wid, dim),
                           cond.reshape(bsz, hgt * wid, -1))
        s = s.reshape(bsz, hgt, wid)
        y_ssm, state = self.scan(xn, s)
        y_att = self.tile_attn(xn)
        g = torch.sigmoid(self.gate(xn))
        x = x + g * y_ssm + (1.0 - g) * y_att
        x = x + self.ffn(self.norm2(x))
        return x, s, state




class RiskDepth(nn.Module):
    """Monocular depth + near-field obstacle risk network.

    Input : RGB frame (B, 3, H, W); optional apparent-motion magnitude
            (B, 1, H, W) and coarse inverse-depth prior (B, 1, H, W);
            optional previous obstacle state summary (B, D).
    Output: dict with inv_depth (B, 1, H, W) > 0, uncertainty (B, 1, H, W) > 0,
            risk (B, 1, H, W) in [0, 1], band coordinate s (B, H, W),
            and state summary (B, D) for the next frame.
    """

    def __init__(self, dim: int = 64, num_stages: int = 3,
                 state_dim: int = 16, window: int = 4):
        super().__init__()
        self.stem = nn.Conv2d(3, dim, 3, padding=1)
        self.blocks = nn.ModuleList(
            RiskDepthBlock(dim, state_dim, window) for _ in range(num_stages))
        self.inv_depth_head = nn.Conv2d(dim, 1, 3, padding=1)
        self.uncertainty_head = nn.Conv2d(dim, 1, 3, padding=1)
        self.risk_head = nn.Conv2d(dim, 1, 3, padding=1)

    @staticmethod
    def _conditioning(rgb, motion, coarse_inv_depth):
        bsz, _, hgt, wid = rgb.shape
        if motion is None:
            motion = torch.zeros(bsz, 1, hgt, wid, device=rgb.device)
        if coarse_inv_depth is None:
            coarse_inv_depth = torch.zeros(bsz, 1, hgt, wid, device=rgb.device)
        gray = rgb.mean(dim=1, keepdim=True)
        grad = (gray[:, :, :, 1:] - gray[:, :, :, :-1]).abs()
        texture = F.pad(grad, (0, 1))
        texture = texture / (texture.amax(dim=(2, 3), keepdim=True) + 1e-6)
        cond = torch.cat([motion, coarse_inv_depth, texture], dim=1)
        return cond.permute(0, 2, 3, 1)  # (B, H, W, 3)

    def forward(self, rgb, motion=None, coarse_inv_depth=None, prev_state=None):
        cond = self._conditioning(rgb, motion, coarse_inv_depth)
        x = self.stem(rgb).permute(0, 2, 3, 1)
        s = state = None
        for block in self.blocks:
            x, s, state = block(x, cond, prev_state)
            prev_state = None  # exchange enters at the first stage
        feat = x.permute(0, 3, 1, 2)
        return {
            "inv_depth": F.softplus(self.inv_depth_head(feat)) + 1e-3,
            "uncertainty": F.softplus(self.uncertainty_head(feat)) + 1e-3,
            "risk": torch.sigmoid(self.risk_head(feat)),
            "s": s,
            "state": state,
        }


def riskdepth_loss(out, gt_inv_depth, gt_risk=None, closing_velocity=None,
                   aux_weight: float = 0.1, risk_weight: float = 1.0):
    """Inverse-depth L1 + uncertainty NLL + risk BCE + router auxiliary loss.

    The auxiliary term encourages the band coordinate s to match a risk score
    derived from ground-truth inverse depth (and closing velocity if given),
    as in the paper. gt_risk defaults to near-field mask (inv_depth > median).
    """
    err = (out["inv_depth"] - gt_inv_depth).abs()
    depth_loss = err.mean()
    nll = (err / out["uncertainty"] + torch.log(out["uncertainty"])).mean()
    if gt_risk is None:
        thresh = gt_inv_depth.median()
        gt_risk = (gt_inv_depth > thresh).float()
    risk_loss = F.binary_cross_entropy(out["risk"], gt_risk)
    risk_score = gt_inv_depth.squeeze(1)
    risk_score = risk_score / (risk_score.amax(dim=(1, 2), keepdim=True) + 1e-6)
    if closing_velocity is not None:
        cv = closing_velocity / (closing_velocity.amax() + 1e-6)
        risk_score = (0.5 * risk_score + 0.5 * cv).clamp(0, 1)
    aux = F.mse_loss(out["s"], risk_score)
    total = depth_loss + 0.1 * nll + risk_weight * risk_loss + aux_weight * aux
    parts = {"depth": depth_loss.detach(), "nll": nll.detach(),
             "risk": risk_loss.detach(), "aux": aux.detach()}
    return total, parts


if __name__ == "__main__":
    model = RiskDepth(dim=32, num_stages=2)
    rgb = torch.rand(2, 3, 16, 16)
    out = model(rgb, motion=torch.rand(2, 1, 16, 16))
    print({k: tuple(v.shape) for k, v in out.items()})
