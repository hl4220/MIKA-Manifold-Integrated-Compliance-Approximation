# Authors: Haolin Li, Chuanjie Cui, Yuyang Miao, Jinshuai Bai, Yuantong Gu, Weiqiu Chen
# Date: 2026-12-10
# Description: Define the PyTorch 3D dual-manifold Ricker MIKA compliance operator for the perforated linear cube.

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

###############################################################################
# Model hyperparameters
###############################################################################

OUTER_SIZE = 1.0
NUMBER_OF_HEADS = 128
MLP_WIDTH = 224
MLP_HIDDEN_LAYERS = 3
SPECTRAL_RANK = 16
MIN_KERNEL_WIDTH = 0.25
MAX_KERNEL_WIDTH = 2.50
INIT_KERNEL_WIDTH = 1.00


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
    spectral_weights = (spectral_weights / spectral_weights.sum()).astype(np.float32)
    return torch.from_numpy(frequencies), torch.from_numpy(np.sqrt(spectral_weights))


class ResidualMLP(nn.Module):
    """3D coordinate MLP with residual GELU hidden layers."""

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


###############################################################################
# 3D MIKA compliance neural operator
###############################################################################

class MIKAOperator(nn.Module):
    """3D fixed-support dual-manifold Ricker MIKA compliance neural operator."""

    def __init__(self):
        super().__init__()
        frac = (INIT_KERNEL_WIDTH - MIN_KERNEL_WIDTH) / (MAX_KERNEL_WIDTH - MIN_KERNEL_WIDTH)
        width_logit = float(np.log(frac / (1.0 - frac)))

        self.query_coordinate_map = ResidualMLP(3, MLP_WIDTH, MLP_HIDDEN_LAYERS, NUMBER_OF_HEADS)
        self.source_coordinate_map = ResidualMLP(3, MLP_WIDTH, MLP_HIDDEN_LAYERS, NUMBER_OF_HEADS)
        self.force_projection = nn.Linear(3, NUMBER_OF_HEADS, bias=False)
        self.output_projection = nn.Linear(NUMBER_OF_HEADS, 3, bias=False)
        self.kernel_width_logit = nn.Parameter(torch.full((NUMBER_OF_HEADS,), width_logit, dtype=torch.float32))

        nn.init.xavier_uniform_(self.force_projection.weight)
        nn.init.xavier_uniform_(self.output_projection.weight, gain=0.1)

        freqs, sqrt_w = ricker_frequencies(SPECTRAL_RANK)
        self.register_buffer("freqs", freqs, persistent=False)
        self.register_buffer("sqrt_w", sqrt_w, persistent=False)

    def forward(self, query_coords, source_coords, source_forces, source_mask):
        """Predict normalized 3D displacements at query_coords (Nq, 3) from boundary forces (B, Ns, 3)."""
        q_norm = 2.0 * query_coords / OUTER_SIZE - 1.0
        s_norm = 2.0 * source_coords / OUTER_SIZE - 1.0

        q_feat = self.query_coordinate_map(q_norm)
        s_feat = self.source_coordinate_map(s_norm)

        kw = MIN_KERNEL_WIDTH + (MAX_KERNEL_WIDTH - MIN_KERNEL_WIDTH) * torch.sigmoid(self.kernel_width_logit)
        q_phase = (q_feat.unsqueeze(-1) / kw[None, :, None]) * self.freqs
        s_phase = (s_feat.unsqueeze(-1) / kw[None, None, :, None]) * self.freqs

        q_cos = torch.cos(q_phase) * self.sqrt_w
        q_sin = torch.sin(q_phase) * self.sqrt_w
        s_cos = torch.cos(s_phase) * self.sqrt_w
        s_sin = torch.sin(s_phase) * self.sqrt_w

        force_feat = self.force_projection(source_forces * source_mask.unsqueeze(-1))
        cos_coeff = torch.einsum("bshr,bsh->bhr", s_cos, force_feat)
        sin_coeff = torch.einsum("bshr,bsh->bhr", s_sin, force_feat)
        latent = torch.einsum("qhr,bhr->bqh", q_cos, cos_coeff) + torch.einsum("qhr,bhr->bqh", q_sin, sin_coeff)
        return self.output_projection(latent)


def parameter_count(model):
    """Count total scalar trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
