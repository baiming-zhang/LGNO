"""Compact LGNO model definition for Case 5 (2D Gross-Pitaevskii, component-folded)."""
from __future__ import annotations

import torch
import torch.nn as nn


def channel_mean_std(x, eps=1e-8):
    """
    x: [B,C,H,W]
    Return mean/std with shape [1,C,1,1].
    """
    mean = x.mean(dim=(0, 2, 3), keepdim=True)
    std = x.std(dim=(0, 2, 3), keepdim=True).clamp_min(eps)
    return mean, std


def compute_train_stats(u_train, f_train, eps=1e-8):
    """
    Statistics are computed from training data only.
    No governing-equation information is used.
    """
    u_mean, u_std = channel_mean_std(u_train, eps=eps)
    f_mean, f_std = channel_mean_std(f_train, eps=eps)

    psi_re = u_train[:, 0:1]
    psi_im = u_train[:, 1:2]
    amp2 = psi_re ** 2 + psi_im ** 2
    amp2_mean, amp2_std = channel_mean_std(amp2, eps=eps)

    return {
        "u_mean": u_mean,
        "u_std": u_std,
        "f_mean": f_mean,
        "f_std": f_std,
        "amp2_mean": amp2_mean,
        "amp2_std": amp2_std,
    }


class NormalizedResidualLGNOAmp2(nn.Module):
    """
    LGNO variant for the generated GPE-like data without any explicit V prior.

    The model does not add V*psi separately and does not fold V into the center
    stencil coefficient by hand. Instead, V is normalized and passed to the MLP
    as a local conditioning feature. The MLP must learn the full local stencil
    coefficient vector from data.

    For q = Re(psi) or Im(psi):

        feature_q = [stencil(q_norm), V_norm_center, |psi|^2_norm_center]
        alpha_q = shared_base + SharedMLP(feature_q)
        f_q_norm = sum_k alpha_q,k * (q_raw,k / q_std) - f_mean_q / f_std_q

    After inverse normalization, the physical prediction is

        f_q = f_std_q * sum_k alpha_q,k * (q_raw,k / q_std),

    so the output remains in local coefficient-times-field form and contains no
    additive physical bias. Any V-dependent coefficient must be learned by the
    MLP through the V input feature.
    """

    def __init__(
        self,
        stats,
        out_channels=2,
        hidden=64,
        depth=3,
        stencil="5pt",
        dropout=0.0,
        last_scale=1e-3,
        variant="folded",
    ):
        super().__init__()

        assert out_channels == 2, "For this dataset, out_channels should be 2."
        assert stencil in ["5pt", "9pt"], "stencil must be '5pt' or '9pt'."
        assert depth >= 2, "depth should be at least 2."
        assert variant == "folded", "Only variant='folded' is supported here."

        self.out_channels = out_channels
        self.stencil = stencil
        self.variant = variant

        if stencil == "5pt":
            self.offsets = [
                (0, 0),
                (-1, 0),
                (1, 0),
                (0, -1),
                (0, 1),
            ]
        else:
            self.offsets = [
                (-1, -1), (-1, 0), (-1, 1),
                (0, -1),  (0, 0),  (0, 1),
                (1, -1),  (1, 0),  (1, 1),
            ]

        self.num_points = len(self.offsets)
        self.center_index = self.offsets.index((0, 0))

        # ------------------------------------------------------------
        # Dimensions
        # ------------------------------------------------------------
        # Dot-product part for each branch:
        #   one scalar field stencil only, either Re or Im.
        #   5pt: 5
        #   9pt: 9
        self.dot_dim = self.num_points

        # Shared MLP input for each branch:
        #   q_norm stencil + V_norm center + |psi|^2_norm center
        #   5pt: 5 + 1 + 1 = 7
        #   9pt: 9 + 1 + 1 = 11
        self.weight_input_dim = self.num_points + 2

        # Keep local_dim name for compatibility with the original interface.
        self.local_dim = self.weight_input_dim

        # Register normalization statistics as buffers, so they are saved in state_dict.
        self.register_buffer("u_mean", stats["u_mean"].detach().clone())
        self.register_buffer("u_std", stats["u_std"].detach().clone())
        self.register_buffer("f_mean", stats["f_mean"].detach().clone())
        self.register_buffer("f_std", stats["f_std"].detach().clone())
        self.register_buffer("amp2_mean", stats["amp2_mean"].detach().clone())
        self.register_buffer("amp2_std", stats["amp2_std"].detach().clone())

        def make_weight_net():
            layers = []
            in_dim = self.weight_input_dim

            for _ in range(depth - 1):
                layers.append(nn.Linear(in_dim, hidden))
                layers.append(nn.SiLU())
                layers.append(nn.LayerNorm(hidden))
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))
                in_dim = hidden

            layers.append(nn.Linear(in_dim, self.num_points))
            return nn.Sequential(*layers)

        # Folded/main LGNO: Re and Im branches share one weight MLP and one base stencil.
        self.net = make_weight_net()
        self.weight_base = nn.Parameter(torch.zeros(1, self.num_points, 1, 1))
        self.reset_parameters(last_scale=last_scale)

    def reset_parameters(self, last_scale=1e-3):
        def reset_net(net):
            linears = [m for m in net.modules() if isinstance(m, nn.Linear)]

            for m in linears[:-1]:
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

            # Small final-layer initialization keeps the initial learned weights small.
            # No exact V contribution is added or folded into the coefficients.
            last = linears[-1]
            nn.init.normal_(last.weight, mean=0.0, std=last_scale)
            nn.init.zeros_(last.bias)

        reset_net(self.net)
        nn.init.zeros_(self.weight_base)

    def normalize_u(self, u):
        return (u - self.u_mean) / self.u_std

    def normalize_amp2(self, amp2):
        return (amp2 - self.amp2_mean) / self.amp2_std

    def normalize_f(self, f):
        return (f - self.f_mean) / self.f_std

    def denormalize_f(self, f_norm):
        return f_norm * self.f_std + self.f_mean

    def scale_q(self, u, branch="re"):
        """
        Std-scale q without subtracting its mean.

        Using q_raw / q_std preserves constant components while still shrinking
        the effective learned stencil coefficients by q_std / f_std.
        """
        if branch == "re":
            return u[:, 0:1] / self.u_std[:, 0:1]
        if branch == "im":
            return u[:, 1:2] / self.u_std[:, 1:2]
        raise ValueError(f"branch must be 're' or 'im', got {branch}")

    def periodic_patch(self, x):
        """
        x: [B,1,H,W]
        return: [B,num_points,H,W]
        """
        return torch.cat(
            [torch.roll(x, shifts=(dy, dx), dims=(2, 3)) for dy, dx in self.offsets],
            dim=1,
        )

    def build_branch_feature(self, u, branch="re"):
        """
        Build the shared-MLP input for one scalar branch.

        branch='re': feature = [stencil(Re_norm), V_norm_center, |psi|^2_norm_center]
        branch='im': feature = [stencil(Im_norm), V_norm_center, |psi|^2_norm_center]

        V is used only as a normalized MLP input feature. No explicit V*psi
        contribution is added in forward().
        """
        if u.dim() != 4 or u.shape[1] != 3:
            raise ValueError(f"Expected u shape [B,3,H,W], got {tuple(u.shape)}")
        if branch not in ["re", "im"]:
            raise ValueError(f"branch must be 're' or 'im', got {branch}")

        psi_re_raw = u[:, 0:1]
        psi_im_raw = u[:, 1:2]
        amp2_raw = psi_re_raw ** 2 + psi_im_raw ** 2

        u_norm = self.normalize_u(u)
        amp2_norm = self.normalize_amp2(amp2_raw)

        q_norm = u_norm[:, 0:1] if branch == "re" else u_norm[:, 1:2]
        v_norm = u_norm[:, 2:3]
        q_patch_norm = self.periodic_patch(q_norm)

        local_feature = torch.cat(
            [q_patch_norm, v_norm, amp2_norm],
            dim=1,
        )
        return local_feature

    def build_local_feature(self, u):
        """
        Compatibility function used by diagnostics.
        Returns the Re-branch feature. The Im branch uses the same feature layout
        but replaces Re stencil by Im stencil.
        """
        return self.build_branch_feature(u, branch="re")

    def build_psi_local(self, u):
        """
        Compatibility function.
        Return normalized Re and Im stencil variables concatenated:
            [Re_norm stencil, Im_norm stencil]
        This is not used in the new forward pass, but keeps old diagnostics safer.
        """
        if u.dim() != 4 or u.shape[1] != 3:
            raise ValueError(f"Expected u shape [B,3,H,W], got {tuple(u.shape)}")

        u_norm = self.normalize_u(u)
        re_patch = self.periodic_patch(u_norm[:, 0:1])
        im_patch = self.periodic_patch(u_norm[:, 1:2])
        return torch.cat([re_patch, im_patch], dim=1)

    def predict_branch_weights(self, u, branch="re"):
        """
        Predict full normalized stencil weights for one branch.

        Return:
            weights: [B,num_points,H,W]
        """
        B, C, H, W = u.shape
        assert C == 3, f"Expected input channels = 3, got {C}"

        feature = self.build_branch_feature(u, branch=branch)
        feature_flat = feature.permute(0, 2, 3, 1).reshape(-1, self.weight_input_dim)
        learned_weights = self.net(feature_flat)
        learned_weights = learned_weights.view(B, H, W, self.num_points)
        learned_weights = learned_weights.permute(0, 3, 1, 2).contiguous()

        return learned_weights + self.weight_base

    def forward(self, u):
        """
        Return normalized prediction of f.

        Input:
            u: [B,3,H,W]
               channel 0 = Re(psi)
               channel 1 = Im(psi)
               channel 2 = V

        Output:
            out_norm: [B,2,H,W]
                      normalized [Re(Hpsi), Im(Hpsi)]

        Structure:
            Re branch:
                [Re_norm stencil, V_norm center, |psi|^2_norm center]
                -> shared MLP -> full stencil weights
                output_norm = weights dot (Re_raw / Re_std) stencil - f_mean_Re / f_std_Re

            Im branch:
                same construction with Im.

        No exact V*psi term is added, and no V contribution is manually folded
        into the center coefficient. V can affect the output only through the
        MLP-generated weights.
        """
        B, C, H, W = u.shape
        assert C == 3, f"Expected input channels = 3, got {C}"

        re_patch_scaled = self.periodic_patch(self.scale_q(u, branch="re"))
        im_patch_scaled = self.periodic_patch(self.scale_q(u, branch="im"))

        # MLP-generated full normalized stencil weights.
        # V is included in build_branch_feature(), not added explicitly here.
        w_re = self.predict_branch_weights(u, branch="re")
        w_im = self.predict_branch_weights(u, branch="im")

        pred_re_norm = torch.sum(w_re * re_patch_scaled, dim=1, keepdim=True)
        pred_im_norm = torch.sum(w_im * im_patch_scaled, dim=1, keepdim=True)

        # Output centering for normalized-space training. In physical space this
        # cancels exactly after denormalize_f(), so no physical bias is added.
        pred_re_norm = pred_re_norm - self.f_mean[:, 0:1] / self.f_std[:, 0:1]
        pred_im_norm = pred_im_norm - self.f_mean[:, 1:2] / self.f_std[:, 1:2]

        return torch.cat([pred_re_norm, pred_im_norm], dim=1)

    @torch.no_grad()
    def predict_physical(self, u):
        f_norm = self.forward(u)
        return self.denormalize_f(f_norm)
