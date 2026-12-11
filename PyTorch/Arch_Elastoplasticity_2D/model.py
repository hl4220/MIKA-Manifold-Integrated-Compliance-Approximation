# Authors: Haolin Li, Chuanjie Cui, Yuyang Miao, Jinshuai Bai, Yuantong Gu, Weiqiu Chen
# Date: 2026-12-10
# Description: Define the PyTorch 2D Omega-arch elastoplasticity MIKA operator for closed-loop hysteresis rollouts.

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

###############################################################################
# Model hyperparameters
###############################################################################

NUMBER_OF_HEADS = 64
SPECTRAL_RANK = 16
MAP_WIDTH = 192
READOUT_WIDTH = 192
STATE_READOUT_WIDTH = 154
TRIAL_DRIVE_CHANNELS = 16
LOCAL_CONTEXT_CHANNELS = 9
LOCAL_TRIAL_CHANNELS = 3 + TRIAL_DRIVE_CHANNELS

MIN_KERNEL_WIDTH = 0.75
MAX_KERNEL_WIDTH = 2.00
INIT_KERNEL_WIDTH = 1.25
PAIR_RMS_EPS = 1e-8
PEEQ_NEGATIVE_SLOPE = 0.05
FIXED_SOURCE_SUM_SCALE = 41.0


###############################################################################
# Residual MLP and spectral Ricker quadrature
###############################################################################

def ricker_frequencies(rank=SPECTRAL_RANK):
    """Positive Gauss-Hermite frequencies and weights for the signed Ricker wavelet."""
    nodes, weights = np.polynomial.hermite.hermgauss(2 * rank)
    positive = nodes > 0.0
    nodes = nodes[positive]
    weights = weights[positive]
    freqs = (np.sqrt(2.0) * nodes).astype(np.float32)
    spec_w = 4.0 * weights * (nodes ** 2) / np.sqrt(np.pi)
    spec_w = (spec_w / np.sum(spec_w, dtype=np.float64)).astype(np.float32)
    return torch.from_numpy(freqs), torch.from_numpy(np.sqrt(spec_w))


class TwoLayerResMLP(nn.Module):
    """2-layer residual GELU MLP supporting context-centered evaluation."""

    def __init__(self, in_dim, out_dim, width, out_scale=1.0):
        super().__init__()
        self.input_linear = nn.Linear(in_dim, width)
        self.hidden_linear = nn.Linear(width, width)
        self.output_linear = nn.Linear(width, out_dim)
        nn.init.xavier_uniform_(self.input_linear.weight)
        nn.init.zeros_(self.input_linear.bias)
        nn.init.xavier_uniform_(self.hidden_linear.weight)
        nn.init.zeros_(self.hidden_linear.bias)
        nn.init.xavier_uniform_(self.output_linear.weight, gain=out_scale)
        nn.init.zeros_(self.output_linear.bias)

    def forward(self, x):
        h = F.gelu(self.input_linear(x), approximate="tanh")
        h = h + F.gelu(self.hidden_linear(h), approximate="tanh")
        return self.output_linear(h)

    def centered_context_forward(self, context, delta_trial):
        full_in = torch.cat([context, delta_trial], dim=-1)
        zero_in = torch.cat([context, torch.zeros_like(delta_trial)], dim=-1)
        return self.forward(full_in) - self.forward(zero_in)


###############################################################################
# MIKA elastoplasticity neural operator
###############################################################################

class MIKAElastoplasticOperator(nn.Module):
    """2D dual-manifold trial + local return + single-manifold eigenstrain neural operator."""

    def __init__(self):
        super().__init__()
        frac = (INIT_KERNEL_WIDTH - MIN_KERNEL_WIDTH) / (MAX_KERNEL_WIDTH - MIN_KERNEL_WIDTH)
        kw_logit = float(np.log(frac / (1.0 - frac)))

        self.source_map = TwoLayerResMLP(2, NUMBER_OF_HEADS, MAP_WIDTH)
        self.query_map = TwoLayerResMLP(2, NUMBER_OF_HEADS, MAP_WIDTH)
        self.force_weight = nn.Linear(2, NUMBER_OF_HEADS, bias=False)
        self.cross_kernel_logit = nn.Parameter(torch.full((NUMBER_OF_HEADS,), kw_logit, dtype=torch.float32))
        self.elastic_u_weight = nn.Linear(NUMBER_OF_HEADS, 2, bias=False)
        self.trial_drive_weight = nn.Linear(NUMBER_OF_HEADS, TRIAL_DRIVE_CHANNELS, bias=False)
        self.return_mlp = TwoLayerResMLP(
            LOCAL_CONTEXT_CHANNELS + LOCAL_TRIAL_CHANNELS, NUMBER_OF_HEADS, READOUT_WIDTH, out_scale=0.1
        )
        self.self_chart = TwoLayerResMLP(2, NUMBER_OF_HEADS, MAP_WIDTH)
        self.self_kernel_logit = nn.Parameter(torch.full((NUMBER_OF_HEADS,), kw_logit, dtype=torch.float32))
        self.plastic_u_weight = nn.Linear(NUMBER_OF_HEADS, 2, bias=False)
        self.feedback_weight = nn.Linear(NUMBER_OF_HEADS, TRIAL_DRIVE_CHANNELS, bias=False)
        self.state_readout = TwoLayerResMLP(
            LOCAL_CONTEXT_CHANNELS + NUMBER_OF_HEADS + NUMBER_OF_HEADS + 3, 4, STATE_READOUT_WIDTH, out_scale=0.1
        )

        nn.init.xavier_uniform_(self.force_weight.weight)
        nn.init.xavier_uniform_(self.elastic_u_weight.weight, gain=0.5)
        nn.init.xavier_uniform_(self.trial_drive_weight.weight, gain=0.5)
        nn.init.xavier_uniform_(self.plastic_u_weight.weight, gain=0.05)
        nn.init.xavier_uniform_(self.feedback_weight.weight, gain=0.1)

        freqs, sqrt_w = ricker_frequencies(SPECTRAL_RANK)
        self.register_buffer("freqs", freqs, persistent=False)
        self.register_buffer("sqrt_w", sqrt_w, persistent=False)
        self.register_buffer("flip_vec2", torch.tensor([-1.0, 1.0], dtype=torch.float32), persistent=False)
        half = TRIAL_DRIVE_CHANNELS // 2
        drive_signs = torch.cat([torch.ones(half), -torch.ones(TRIAL_DRIVE_CHANNELS - half)])
        self.register_buffer("drive_signs", drive_signs, persistent=False)

    def _spectral_features(self, norm_val):
        phase = norm_val.unsqueeze(-1) * self.freqs
        return torch.cos(phase) * self.sqrt_w, torch.sin(phase) * self.sqrt_w

    @staticmethod
    def _extract_strain(gx_h, gy_h, u_field):
        u_c = u_field - u_field.mean(dim=-2, keepdim=True)
        exx = torch.einsum("ph,bh->bp", gx_h, u_c[..., 0])
        eyy = torch.einsum("ph,bh->bp", gy_h, u_c[..., 1])
        exy = 0.5 * (torch.einsum("ph,bh->bp", gy_h, u_c[..., 0]) + torch.einsum("ph,bh->bp", gx_h, u_c[..., 1]))
        return torch.stack([exx, eyy, exy], dim=-1)

    def precompute_sequence_geometry(self, coordinates, history_weights, source_coords, source_mask):
        """Precompute dual-manifold trial and single-manifold eigenstrain spectral features for a trajectory batch."""
        norm_w = history_weights / torch.clamp(history_weights.sum(), min=1e-12)

        q_pos = self.query_map(coordinates)
        q_mir = self.query_map(coordinates * self.flip_vec2)
        c_center = (0.5 * (q_pos + q_mir) * norm_w[:, None]).sum(dim=0)
        c_var = (0.5 * ((q_pos - c_center[None, :]) ** 2 + (q_mir - c_center[None, :]) ** 2) * norm_w[:, None]).sum(dim=0)
        kw_c = MIN_KERNEL_WIDTH + (MAX_KERNEL_WIDTH - MIN_KERNEL_WIDTH) * torch.sigmoid(self.cross_kernel_logit)
        c_scale = kw_c * torch.sqrt(2.0 * c_var + PAIR_RMS_EPS)

        cos_qp, sin_qp = self._spectral_features((q_pos - c_center[None, :]) / c_scale[None, :])
        cos_qm, sin_qm = self._spectral_features((q_mir - c_center[None, :]) / c_scale[None, :])

        s_pos = self.source_map(source_coords)
        s_mir = self.source_map(source_coords * self.flip_vec2)
        cos_sp, sin_sp = self._spectral_features((s_pos - c_center[None, None, :]) / c_scale[None, None, :])
        cos_sm, sin_sm = self._spectral_features((s_mir - c_center[None, None, :]) / c_scale[None, None, :])
        s_msk = source_mask[..., None, None]

        self_h = self.self_chart(coordinates)
        s_center = (self_h * norm_w[:, None]).sum(dim=0)
        s_var = (((self_h - s_center[None, :]) ** 2) * norm_w[:, None]).sum(dim=0)
        kw_s = MIN_KERNEL_WIDTH + (MAX_KERNEL_WIDTH - MIN_KERNEL_WIDTH) * torch.sigmoid(self.self_kernel_logit)
        s_scale = kw_s * torch.sqrt(2.0 * s_var + PAIR_RMS_EPS)
        cos_sh, sin_sh = self._spectral_features((self_h - s_center[None, :]) / s_scale[None, :])

        return {
            "norm_w": norm_w,
            "cos_qp": cos_qp,
            "sin_qp": sin_qp,
            "cos_qm": cos_qm,
            "sin_qm": sin_qm,
            "cos_sp": cos_sp * s_msk,
            "sin_sp": sin_sp * s_msk,
            "cos_sm": cos_sm * s_msk,
            "sin_sm": sin_sm * s_msk,
            "cos_sh": cos_sh,
            "sin_sh": sin_sh,
        }

    def forward_step(self, geom, gx_h, gy_h, coordinates, history_values, delta_force, free_mask):
        """Advance one incremental elastoplastic load step (history_n, delta_f_n) -> delta_state_n."""
        bsz = history_values.shape[0]
        coords_b = coordinates.unsqueeze(0).expand(bsz, -1, -1)

        u_h = history_values[..., :2]
        z_h = history_values[..., 2:]
        eps_el = self._extract_strain(gx_h, gy_h, u_h) - z_h[..., :3]
        context_h = torch.cat([coords_b, eps_el, z_h], dim=-1)

        f_pos = self.force_weight(delta_force)
        f_mir = self.force_weight(delta_force * self.flip_vec2)

        agg_pos = (
            torch.einsum("qhr,bhr->bqh", geom["cos_qp"], torch.einsum("bshr,bsh->bhr", geom["cos_sp"], f_pos))
            + torch.einsum("qhr,bhr->bqh", geom["sin_qp"], torch.einsum("bshr,bsh->bhr", geom["sin_sp"], f_pos))
        ) / FIXED_SOURCE_SUM_SCALE
        agg_mir = (
            torch.einsum("qhr,bhr->bqh", geom["cos_qm"], torch.einsum("bshr,bsh->bhr", geom["cos_sm"], f_mir))
            + torch.einsum("qhr,bhr->bqh", geom["sin_qm"], torch.einsum("bshr,bsh->bhr", geom["sin_sm"], f_mir))
        ) / FIXED_SOURCE_SUM_SCALE

        du_el = 0.5 * (self.elastic_u_weight(agg_pos) + self.elastic_u_weight(agg_mir) * self.flip_vec2)
        dt_el = 0.5 * (self.trial_drive_weight(agg_pos) + self.trial_drive_weight(agg_mir) * self.drive_signs)
        deps_el = self._extract_strain(gx_h, gy_h, du_el)

        psi_1 = self.return_mlp.centered_context_forward(context_h, torch.cat([deps_el, dt_el], dim=-1))
        w_psi_1 = psi_1 * geom["norm_w"][None, :, None]
        g_1 = (
            torch.einsum("qkr,bkr->bqk", geom["cos_sh"], torch.einsum("hkr,bhk->bkr", geom["cos_sh"], w_psi_1))
            + torch.einsum("qkr,bkr->bqk", geom["sin_sh"], torch.einsum("hkr,bhk->bkr", geom["sin_sh"], w_psi_1))
        )
        du_pl_1 = self.plastic_u_weight(g_1)

        deps_2 = deps_el + self._extract_strain(gx_h, gy_h, du_pl_1)
        dt_2 = dt_el + self.feedback_weight(g_1)
        psi_2 = self.return_mlp.centered_context_forward(context_h, torch.cat([deps_2, dt_2], dim=-1))
        w_psi_2 = psi_2 * geom["norm_w"][None, :, None]
        g_2 = (
            torch.einsum("qkr,bkr->bqk", geom["cos_sh"], torch.einsum("hkr,bhk->bkr", geom["cos_sh"], w_psi_2))
            + torch.einsum("qkr,bkr->bqk", geom["sin_sh"], torch.einsum("hkr,bhk->bkr", geom["sin_sh"], w_psi_2))
        )
        du_pl_2 = self.plastic_u_weight(g_2)

        du_total = (du_el + du_pl_2) * free_mask[None, :, None]
        raw_state = self.state_readout.centered_context_forward(context_h, torch.cat([psi_2, g_2, deps_2], dim=-1))
        raw_dpeeq = raw_state[..., 3:4]
        hard_relu = F.relu(raw_dpeeq)
        leaky = F.leaky_relu(raw_dpeeq, negative_slope=PEEQ_NEGATIVE_SLOPE)
        dpeeq = (hard_relu - leaky).detach() + leaky
        return torch.cat([du_total, raw_state[..., :3], dpeeq], dim=-1)

    def rollout_sequence(self, coordinates, history_weights, gx_h, gy_h, free_mask, update_ratio,
                         init_state, src_coords, src_df, src_mask):
        """Roll out a 20-step closed-loop elastoplastic loading path."""
        geom = self.precompute_sequence_geometry(coordinates, history_weights, src_coords, src_mask)
        curr_hist = init_state
        increments, histories = [], []
        for t in range(src_df.shape[1]):
            inc = self.forward_step(geom, gx_h, gy_h, coordinates, curr_hist, src_df[:, t], free_mask)
            curr_hist = curr_hist + inc * update_ratio[None, None, :]
            increments.append(inc)
            histories.append(curr_hist)
        return torch.stack(increments, dim=1), torch.stack(histories, dim=1)


def parameter_count(model):
    """Count total scalar trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
