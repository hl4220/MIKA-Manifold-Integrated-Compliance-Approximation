# Authors: Haolin Li, Chuanjie Cui, Yuyang Miao, Jinshuai Bai, Yuantong Gu, Weiqiu Chen
# Date: 2026-12-10
# Description: Define the PyTorch 2D action-conditioned dual-manifold Ricker MIKA damage operator for brittle fracture.

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

###############################################################################
# Model hyperparameters
###############################################################################

NUMBER_OF_HEADS = 64
MLP_WIDTH = 128
SPECTRAL_RANK = 16
LENGTH_MM = 200.0
X_SCALE_MM = 0.24
Y_SCALE_MM = 0.16
MIN_KERNEL_WIDTH = 0.75
MAX_KERNEL_WIDTH = 2.00
INIT_KERNEL_WIDTH = 1.25
PAIR_RMS_EPS = 1e-8


###############################################################################
# Residual MLP and spectral Ricker quadrature
###############################################################################

def ricker_frequencies(rank=SPECTRAL_RANK):
    """Positive Gauss-Hermite frequencies and weights for the signed Ricker wavelet."""
    nodes, weights = np.polynomial.hermite.hermgauss(2 * rank)
    positive = nodes > 0.0
    freqs = (np.sqrt(2.0) * nodes[positive]).astype(np.float32)
    spec_w = 4.0 / np.sqrt(np.pi) * weights[positive] * (nodes[positive] ** 2)
    amp = np.sqrt(spec_w / spec_w.sum()).astype(np.float32)
    return torch.from_numpy(freqs), torch.from_numpy(amp)


class TwoLayerResMLP(nn.Module):
    """2-layer residual GELU MLP."""

    def __init__(self, in_dim, out_dim, width=MLP_WIDTH):
        super().__init__()
        self.input_linear = nn.Linear(in_dim, width)
        self.hidden_linear = nn.Linear(width, width)
        self.output_linear = nn.Linear(width, out_dim)
        for layer in (self.input_linear, self.hidden_linear, self.output_linear):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        h = F.gelu(self.input_linear(x), approximate="tanh")
        h = h + F.gelu(self.hidden_linear(h), approximate="tanh")
        return self.output_linear(h)


###############################################################################
# Action-conditioned dual-manifold Ricker MIKA fracture operator
###############################################################################

class MIKAFractureOperator(nn.Module):
    """Action-conditioned 2D dual-manifold Ricker MIKA phase-field damage operator."""

    def __init__(self):
        super().__init__()
        frac = (INIT_KERNEL_WIDTH - MIN_KERNEL_WIDTH) / (MAX_KERNEL_WIDTH - MIN_KERNEL_WIDTH)
        kw_logit = float(np.log(frac / (1.0 - frac)))

        self.query_map = TwoLayerResMLP(4, NUMBER_OF_HEADS, MLP_WIDTH)
        self.source_map = TwoLayerResMLP(8, NUMBER_OF_HEADS, MLP_WIDTH)
        self.source_encoder = TwoLayerResMLP(8, NUMBER_OF_HEADS, MLP_WIDTH)
        self.readout = TwoLayerResMLP(NUMBER_OF_HEADS + 4, 1, MLP_WIDTH)
        nn.init.constant_(self.readout.output_linear.bias, -4.0)
        self.cross_kernel_logit = nn.Parameter(torch.full((NUMBER_OF_HEADS,), kw_logit, dtype=torch.float32))

        freqs, amp = ricker_frequencies(SPECTRAL_RANK)
        self.register_buffer("freqs", freqs, persistent=False)
        self.register_buffer("amp", amp, persistent=False)
        self.register_buffer("load_scale", torch.tensor([X_SCALE_MM, Y_SCALE_MM], dtype=torch.float32), persistent=False)

    def _query_features(self, coords_mm, loads_norm):
        bsz = loads_norm.shape[0]
        coords_norm = 2.0 * coords_mm.unsqueeze(0).expand(bsz, -1, -1) / LENGTH_MM - 1.0
        cond = loads_norm.unsqueeze(1).expand_as(coords_norm)
        return torch.cat([coords_norm, cond], dim=-1)

    def forward(self, loads_mm, query_coords_mm, area_weights, src_coords_mm, src_components, src_weights):
        """Predict continuous phase-field damage d(x, y) in [0, 1] across query_coords_mm (Nq, 2)."""
        bsz = loads_mm.shape[0]
        loads_norm = loads_mm / self.load_scale

        src_w = src_weights / src_weights.sum()
        ref_w = area_weights / area_weights.sum()

        comp_b = src_components.unsqueeze(0).expand(bsz, -1, -1)
        bc_vals = comp_b * loads_norm.unsqueeze(1)
        src_feat = torch.cat([self._query_features(src_coords_mm, loads_norm), comp_b, bc_vals], dim=-1)
        ref_feat = self._query_features(query_coords_mm, loads_norm)

        src_emb = self.source_map(src_feat)
        ref_emb = self.query_map(ref_feat)
        src_val = self.source_encoder(src_feat)

        q_mean = (ref_emb * ref_w[None, :, None]).sum(dim=1)
        q_var = (((ref_emb - q_mean[:, None, :]) ** 2) * ref_w[None, :, None]).sum(dim=1)
        s_mean = (src_emb * src_w[None, :, None]).sum(dim=1)
        s_var = (((src_emb - s_mean[:, None, :]) ** 2) * src_w[None, :, None]).sum(dim=1)

        kw = MIN_KERNEL_WIDTH + (MAX_KERNEL_WIDTH - MIN_KERNEL_WIDTH) * torch.sigmoid(self.cross_kernel_logit)
        scale = kw[None, :] * torch.sqrt(q_var + s_var + (q_mean - s_mean) ** 2 + PAIR_RMS_EPS)
        center = 0.5 * (q_mean + s_mean)

        s_phase = ((src_emb - center[:, None, :]) / scale[:, None, :]).unsqueeze(-1) * self.freqs
        q_phase = ((ref_emb - center[:, None, :]) / scale[:, None, :]).unsqueeze(-1) * self.freqs

        s_cos, s_sin = torch.cos(s_phase) * self.amp, torch.sin(s_phase) * self.amp
        q_cos, q_sin = torch.cos(q_phase) * self.amp, torch.sin(q_phase) * self.amp

        weighted_val = src_val * src_w[None, :, None]
        cos_coeff = torch.einsum("bshr,bsh->bhr", s_cos, weighted_val)
        sin_coeff = torch.einsum("bshr,bsh->bhr", s_sin, weighted_val)
        latent = torch.einsum("bqhr,bhr->bqh", q_cos, cos_coeff) + torch.einsum("bqhr,bhr->bqh", q_sin, sin_coeff)

        logits = self.readout(torch.cat([ref_feat, latent], dim=-1))
        return torch.sigmoid(logits[..., 0])


def parameter_count(model):
    """Count total scalar trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
