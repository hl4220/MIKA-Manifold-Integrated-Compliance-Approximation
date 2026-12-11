# Authors: Haolin Li, Chuanjie Cui, Yuyang Miao, Jinshuai Bai, Yuantong Gu, Weiqiu Chen
# Date: 2026-12-10
# Description: Define the PyTorch 3D nonlinear half-cylinder dual-manifold Ricker MIKA operator.

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

###############################################################################
# Model hyperparameters
###############################################################################

NUMBER_OF_HEADS = 64
MLP_WIDTH = 192
MLP_HIDDEN_LAYERS = 3
SPECTRAL_RANK = 16
MIN_KERNEL_WIDTH = 0.75
MAX_KERNEL_WIDTH = 2.00
INIT_KERNEL_WIDTH = 1.25
FIXED_SUM_SCALE = 64.0


###############################################################################
# Residual coordinate MLP and spectral Ricker basis
###############################################################################

def ricker_frequencies(rank=SPECTRAL_RANK):
    """Positive Gauss-Hermite frequencies and weights for the signed Ricker wavelet."""
    nodes, weights = np.polynomial.hermite.hermgauss(2 * rank)
    positive = nodes > 0.0
    nodes = nodes[positive]
    weights = weights[positive]
    frequencies = (np.sqrt(2.0) * nodes).astype(np.float32)
    spectral_weights = 4.0 * weights * (nodes ** 2) / np.sqrt(np.pi)
    spectral_weights = (spectral_weights / np.sum(spectral_weights, dtype=np.float64)).astype(np.float32)
    return torch.from_numpy(frequencies), torch.from_numpy(np.sqrt(spectral_weights))


class ResidualMLP(nn.Module):
    """Residual GELU MLP supporting zero-centered evaluation."""

    def __init__(self, in_dim, width, hidden_layers, out_dim, out_scale=1.0):
        super().__init__()
        self.input_linear = nn.Linear(in_dim, width)
        self.hidden = nn.ModuleList([nn.Linear(width, width) for _ in range(hidden_layers)])
        self.output_linear = nn.Linear(width, out_dim)
        self._init_weights(out_scale)

    def _init_weights(self, out_scale):
        for layer in [self.input_linear, *self.hidden]:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.xavier_uniform_(self.output_linear.weight, gain=out_scale)
        nn.init.zeros_(self.output_linear.bias)

    def forward(self, x):
        h = F.gelu(self.input_linear(x), approximate="tanh")
        for layer in self.hidden:
            h = h + F.gelu(layer(h), approximate="tanh")
        return self.output_linear(h)

    def centered_forward(self, x):
        return self.forward(x) - self.forward(torch.zeros_like(x))


###############################################################################
# 3D nonlinear MIKA neural operator
###############################################################################

class MIKAOperator(nn.Module):
    """3D fixed-support nonlinear dual-manifold Ricker MIKA neural operator."""

    def __init__(self):
        super().__init__()
        frac = (INIT_KERNEL_WIDTH - MIN_KERNEL_WIDTH) / (MAX_KERNEL_WIDTH - MIN_KERNEL_WIDTH)
        kw_logit = float(np.log(frac / (1.0 - frac)))

        self.query_coordinate_map = ResidualMLP(3, MLP_WIDTH, MLP_HIDDEN_LAYERS, NUMBER_OF_HEADS)
        self.source_coordinate_map = ResidualMLP(3, MLP_WIDTH, MLP_HIDDEN_LAYERS, NUMBER_OF_HEADS)
        self.source_coordinate_map.load_state_dict(self.query_coordinate_map.state_dict())
        self.force_encoder = ResidualMLP(3, MLP_WIDTH, MLP_HIDDEN_LAYERS, NUMBER_OF_HEADS)
        self.readout = ResidualMLP(NUMBER_OF_HEADS, MLP_WIDTH, MLP_HIDDEN_LAYERS, 3, out_scale=0.1)
        self.kernel_width_logit = nn.Parameter(torch.full((NUMBER_OF_HEADS,), kw_logit, dtype=torch.float32))

        freqs, sqrt_w = ricker_frequencies(SPECTRAL_RANK)
        self.register_buffer("freqs", freqs, persistent=False)
        self.register_buffer("sqrt_w", sqrt_w, persistent=False)

    def forward(self, query_coords, source_coords, source_forces, source_mask, ref_query_coords, ref_load_coords):
        """Predict normalized 3D finite-deformation displacements under fixed bottom support."""
        q_in = 2.0 * query_coords - 1.0
        s_in = 2.0 * source_coords - 1.0
        rq_in = 2.0 * ref_query_coords - 1.0
        rs_in = 2.0 * ref_load_coords - 1.0

        q_feat = self.query_coordinate_map(q_in)
        s_feat = self.source_coordinate_map(s_in)

        ref_q = self.query_coordinate_map(rq_in)
        ref_s = self.source_coordinate_map(rs_in)
        q_mean = ref_q.mean(dim=0)
        s_mean = ref_s.mean(dim=0)
        pair_msq = ((ref_q - q_mean) ** 2).mean(dim=0) + ((ref_s - s_mean) ** 2).mean(dim=0) + (q_mean - s_mean) ** 2

        kw = MIN_KERNEL_WIDTH + (MAX_KERNEL_WIDTH - MIN_KERNEL_WIDTH) * torch.sigmoid(self.kernel_width_logit)
        scale = kw * torch.sqrt(pair_msq + 1e-8)
        center = 0.5 * (q_mean + s_mean)

        norm_q = (q_feat - center) / scale
        norm_s = (s_feat - center) / scale
        q_phase = norm_q.unsqueeze(-1) * self.freqs[None, None, :]
        s_phase = norm_s.unsqueeze(-1) * self.freqs[None, None, None, :]

        q_cos = torch.cos(q_phase) * self.sqrt_w
        q_sin = torch.sin(q_phase) * self.sqrt_w
        s_cos = torch.cos(s_phase) * self.sqrt_w
        s_sin = torch.sin(s_phase) * self.sqrt_w

        force_feat = self.force_encoder.centered_forward(source_forces) * source_mask.unsqueeze(-1)
        cos_coeff = torch.einsum("bshr,bsh->bhr", s_cos, force_feat)
        sin_coeff = torch.einsum("bshr,bsh->bhr", s_sin, force_feat)
        latent = (
            torch.einsum("qhr,bhr->bqh", q_cos, cos_coeff) + torch.einsum("qhr,bhr->bqh", q_sin, sin_coeff)
        ) / FIXED_SUM_SCALE
        return self.readout.centered_forward(latent)


def parameter_count(model):
    """Count total scalar trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
