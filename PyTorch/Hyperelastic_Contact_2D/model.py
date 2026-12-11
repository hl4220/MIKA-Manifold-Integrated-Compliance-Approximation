# Authors: Haolin Li, Chuanjie Cui, Yuyang Miao, Jinshuai Bai, Yuantong Gu, Weiqiu Chen
# Date: 2026-12-10
# Description: Define the PyTorch single-ring hyperelastic MIKA boundary-energy and interior displacement neural operator.

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

###############################################################################
# Model hyperparameters
###############################################################################

BOUNDARY_NODES = 192
MODAL_DIM = 65
AUX_DIM = 96

MANIFOLD_WIDTH = 64
MANIFOLD_BLOCKS = 1

POTENTIAL_HEADS = 24
POTENTIAL_RANK = 10
POTENTIAL_WIDTH = 48
POTENTIAL_BLOCKS = 2
POTENTIAL_OUT_CHANNELS = 3

FIELD_HEADS = 64
FIELD_RANK = 16
FIELD_WIDTH = 192
FIELD_BLOCKS = 3


###############################################################################
# Smooth SiLU residual MLP and 1D Ricker quadrature
###############################################################################

def ricker_frequencies(rank):
    """Positive Gauss-Hermite frequencies and weights for the 1D Ricker wavelet."""
    nodes, weights = np.polynomial.hermite.hermgauss(2 * rank)
    pos = nodes > 0.0
    nodes, weights = nodes[pos], weights[pos]
    freqs = np.sqrt(2.0) * nodes
    spec_w = 4.0 * weights * (nodes ** 2) / np.sqrt(np.pi)
    spec_w = spec_w / np.sum(spec_w)
    return torch.from_numpy(freqs.astype(np.float64)), torch.from_numpy(np.sqrt(spec_w).astype(np.float64))


class SmoothResMLP(nn.Module):
    """Smooth SiLU residual MLP supporting zero-centered and zero-Jacobian evaluation."""

    def __init__(self, in_dim, out_dim, width, n_blocks, out_scale=0.05):
        super().__init__()
        self.in_linear = nn.Linear(in_dim, width, dtype=torch.float64)
        self.blocks = nn.ModuleList([nn.Linear(width, width, dtype=torch.float64) for _ in range(n_blocks)])
        self.out_linear = nn.Linear(width, out_dim, dtype=torch.float64)

        nn.init.xavier_uniform_(self.in_linear.weight)
        nn.init.zeros_(self.in_linear.bias)
        for blk in self.blocks:
            nn.init.xavier_uniform_(blk.weight, gain=0.5)
            nn.init.zeros_(blk.bias)
        nn.init.xavier_uniform_(self.out_linear.weight, gain=out_scale)
        nn.init.zeros_(self.out_linear.bias)

    def forward(self, x):
        h = F.silu(self.in_linear(x))
        for blk in self.blocks:
            h = h + F.silu(blk(h))
        return self.out_linear(h)

    def centered_forward(self, x):
        return self.forward(x) - self.forward(torch.zeros_like(x))

    def value_and_jac_at_zero(self):
        """Evaluate f(0) and exact df/dz(0) analytically for quadratic-onset projection."""
        a0 = self.in_linear.bias
        s0 = torch.sigmoid(a0)
        h = a0 * s0
        d0 = s0 * (1.0 + a0 * (1.0 - s0))
        blk_ders = []
        for blk in self.blocks:
            ab = F.linear(h, blk.weight, blk.bias)
            sb = torch.sigmoid(ab)
            h = h + ab * sb
            blk_ders.append((sb * (1.0 + ab * (1.0 - sb)), blk.weight))
        val0 = F.linear(h, self.out_linear.weight, self.out_linear.bias)
        g = self.out_linear.weight
        for db, wb in reversed(blk_ders):
            g = g + (g * db.unsqueeze(0)) @ wb
        jac0 = (g * d0.unsqueeze(0)) @ self.in_linear.weight
        return val0, jac0


###############################################################################
# Single-ring MIKA boundary-to-energy and boundary-to-interior neural operator
###############################################################################

class MIKAHyperelasticOperator(nn.Module):
    """Pure deep-learning MIKA hyperelastic ring operator (boundary manifold, energy, and interior field)."""

    def __init__(self, modal_dim=MODAL_DIM, aux_dim=AUX_DIM, n_nodes=1344, n_interior=1152):
        super().__init__()
        # 1. Boundary manifold decoder: q -> r_aux -> u_b
        self.manifold_mlp = SmoothResMLP(modal_dim, aux_dim, MANIFOLD_WIDTH, MANIFOLD_BLOCKS, out_scale=0.05)
        self.register_buffer("q_rms", torch.tensor(1.0, dtype=torch.float64))
        self.register_buffer("r_rms", torch.tensor(1.0, dtype=torch.float64))
        self.register_buffer("phi_m", torch.zeros(2 * BOUNDARY_NODES, modal_dim, dtype=torch.float64))
        self.register_buffer("phi_aux", torch.zeros(2 * BOUNDARY_NODES, aux_dim, dtype=torch.float64))

        # 2. Pure-coordinate 1D-Ricker boundary energy network: u_b -> Pi
        init_fracs = np.geomspace(0.06, 0.90, POTENTIAL_HEADS)
        init_logits = np.log(init_fracs / (1.0 - init_fracs))
        self.pot_coord_mlp = SmoothResMLP(12, POTENTIAL_HEADS, POTENTIAL_WIDTH, POTENTIAL_BLOCKS, out_scale=1.0)
        self.pot_value_mlp = SmoothResMLP(18, POTENTIAL_HEADS, POTENTIAL_WIDTH, POTENTIAL_BLOCKS, out_scale=1.0)
        self.pot_readout_mlp = SmoothResMLP(
            2 * POTENTIAL_HEADS, POTENTIAL_OUT_CHANNELS, POTENTIAL_WIDTH, POTENTIAL_BLOCKS, out_scale=0.15
        )
        self.pot_kernel_width_logit = nn.Parameter(torch.from_numpy(init_logits.astype(np.float64)))

        f_pot, sw_pot = ricker_frequencies(POTENTIAL_RANK)
        self.register_buffer("pot_freqs_1d", f_pot)
        self.register_buffer("pot_sqrt_w_1d", sw_pot)
        self.register_buffer("pot_coord_scale", torch.tensor(1.0, dtype=torch.float64))
        self.register_buffer("pot_edge_scale", torch.tensor(1.0, dtype=torch.float64))
        self.register_buffer("pot_u_scale", torch.tensor(1.0, dtype=torch.float64))
        self.register_buffer("pot_du_scale", torch.tensor(1.0, dtype=torch.float64))
        self.register_buffer("pot_d2u_scale", torch.tensor(1.0, dtype=torch.float64))
        self.register_buffer("pot_r_out_scale", torch.tensor(1.0, dtype=torch.float64))
        self.register_buffer("pot_floor_stiff", torch.zeros(modal_dim, dtype=torch.float64))

        # 3. 64-head R16 1D-Ricker interior displacement field operator: u_b -> u_full
        self.field_query_coord_mlp = SmoothResMLP(2, FIELD_HEADS, FIELD_WIDTH, FIELD_BLOCKS, out_scale=1.0)
        self.field_source_coord_mlp = SmoothResMLP(2, FIELD_HEADS, FIELD_WIDTH, FIELD_BLOCKS, out_scale=1.0)
        self.field_disp_encoder = SmoothResMLP(2, FIELD_HEADS, FIELD_WIDTH, FIELD_BLOCKS, out_scale=1.0)
        self.field_readout = SmoothResMLP(FIELD_HEADS, 2, FIELD_WIDTH, FIELD_BLOCKS, out_scale=0.05)
        self.field_kernel_width_logit = nn.Parameter(torch.zeros(FIELD_HEADS, dtype=torch.float64))

        f_fld, sw_fld = ricker_frequencies(FIELD_RANK)
        self.register_buffer("field_freqs", f_fld, persistent=False)
        self.register_buffer("field_sqrt_w", sw_fld, persistent=False)

        # Static reference geometry buffers
        self.register_buffer("coordinates", torch.zeros(n_nodes, 2, dtype=torch.float64))
        self.register_buffer("outer_nodes", torch.zeros(BOUNDARY_NODES, dtype=torch.long))
        self.register_buffer("interior_nodes", torch.zeros(n_interior, dtype=torch.long))
        self.register_buffer("outer_weights", torch.ones(BOUNDARY_NODES, dtype=torch.float64))
        self.register_buffer("harmonic_lift", torch.zeros(2 * n_interior, 2 * BOUNDARY_NODES, dtype=torch.float64))
        self.register_buffer("geom_coord_scale", torch.tensor(1.0, dtype=torch.float64))
        self.register_buffer("geom_disp_scale", torch.tensor(1.0, dtype=torch.float64))

    def bind_geometry_and_scales(self, data, q_tr, raux_tr, e_tr):
        """Populate geometry bases and physical normalization scales before training from scratch."""
        dev = self.pot_kernel_width_logit.device
        coords = torch.from_numpy(data["coordinates"]).to(dev)
        outer_nodes = torch.from_numpy(data["outer_nodes"].astype(np.int64)).to(dev)
        interior_nodes = torch.from_numpy(data["interior_nodes"].astype(np.int64)).to(dev)
        outer_w = torch.from_numpy(data["outer_weights"]).to(dev)
        phi_m = torch.from_numpy(data["phi_m"]).to(dev)
        phi_aux = torch.from_numpy(data["phi_aux"]).to(dev)
        harm_lift = torch.from_numpy(data["harmonic_lift"]).to(dev)
        lam0 = data["lambda_0"]

        self.coordinates.copy_(coords)
        self.outer_nodes.copy_(outer_nodes)
        self.interior_nodes.copy_(interior_nodes)
        self.outer_weights.copy_(outer_w)
        self.phi_m.copy_(phi_m)
        self.phi_aux.copy_(phi_aux)
        self.harmonic_lift.copy_(harm_lift)
        self.geom_coord_scale.fill_(data["coord_scale"])
        self.geom_disp_scale.fill_(data["disp_scale"])

        m, n_aux = q_tr.shape[1], raux_tr.shape[1]
        self.q_rms.fill_(float(np.sqrt(np.mean(np.sum(q_tr ** 2, axis=1)) / m)))
        self.r_rms.fill_(float(np.sqrt(np.mean(np.sum(raux_tr ** 2, axis=1)) / n_aux)))

        outer_xy = data["coordinates"][data["outer_nodes"]]
        edge_sc = float(np.mean(np.linalg.norm(np.roll(outer_xy, -1, axis=0) - outer_xy, axis=1)))
        ub_tr = ((data["phi_m"] @ q_tr.T + data["phi_aux"] @ raux_tr.T).T).reshape(-1, BOUNDARY_NODES, 2)
        u_sc = float(np.sqrt(np.mean(ub_tr ** 2)))
        du_sc = float(np.sqrt(np.mean((np.roll(ub_tr, -1, axis=1) - np.roll(ub_tr, 1, axis=1)) ** 2)))
        d2u_sc = float(np.sqrt(np.mean((np.roll(ub_tr, -1, axis=1) - 2.0 * ub_tr + np.roll(ub_tr, 1, axis=1)) ** 2)))
        e_sc = float(np.median(e_tr))

        self.pot_coord_scale.fill_(data["coord_scale"])
        self.pot_edge_scale.fill_(edge_sc)
        self.pot_u_scale.fill_(u_sc)
        self.pot_du_scale.fill_(du_sc)
        self.pot_d2u_scale.fill_(d2u_sc)
        self.pot_r_out_scale.fill_(math.sqrt(2.0 * e_sc))
        self.pot_floor_stiff.copy_(torch.full((m,), 0.005 * float(np.min(lam0)), dtype=torch.float64, device=dev))

    def predict_r_aux(self, q_batch):
        """Predict strictly quadratic-onset residual auxiliary boundary modes (B, 96)."""
        z = q_batch / self.q_rms
        val0, jac0 = self.manifold_mlp.value_and_jac_at_zero()
        return self.r_rms * (self.manifold_mlp(z) - val0.unsqueeze(0) - z @ jac0.T)

    def decode_boundary_u(self, q_batch):
        """Decode boundary displacements u_b in R^(B, 192, 2) from modal coordinates q (B, 65)."""
        r_aux = self.predict_r_aux(q_batch)
        ub_flat = q_batch @ self.phi_m.T + r_aux @ self.phi_aux.T
        return ub_flat.reshape(q_batch.shape[0], BOUNDARY_NODES, 2), r_aux

    def predict_energy(self, q_batch, u_b):
        """Predict hyperelastic strain energy Pi(q) from pure boundary coordinates and displacements."""
        outer_xy = self.coordinates[self.outer_nodes]
        norm_w = self.outer_weights / self.outer_weights.sum()
        sqrt_norm_w = torch.sqrt(norm_w)

        cs, es = self.pot_coord_scale, self.pot_edge_scale
        us, dus, d2us = self.pot_u_scale, self.pot_du_scale, self.pot_d2u_scale

        x0 = outer_xy.unsqueeze(0).expand_as(u_b)
        xd = x0 + u_b
        x0_m1, x0_p1 = torch.roll(x0, 1, dims=1), torch.roll(x0, -1, dims=1)
        xd_m1, xd_p1 = torch.roll(xd, 1, dims=1), torch.roll(xd, -1, dims=1)
        u_m1, u_p1 = torch.roll(u_b, 1, dims=1), torch.roll(u_b, -1, dims=1)

        x0_sten = torch.cat([x0 / cs, (x0_p1 - x0_m1) / (2.0 * es), (x0_p1 - 2.0 * x0 + x0_m1) / es], dim=-1)
        xd_sten = torch.cat([xd / cs, (xd_p1 - xd_m1) / (2.0 * es), (xd_p1 - 2.0 * xd + xd_m1) / es], dim=-1)
        coord_in = torch.cat([x0_sten, xd_sten], dim=-1)
        kw = 0.12 + (2.20 - 0.12) * torch.sigmoid(self.pot_kernel_width_logit)

        phi_1d = self.pot_coord_mlp(coord_in)
        phi_mean = (norm_w[None, :, None] * phi_1d).sum(dim=1)
        phi_var = (norm_w[None, :, None] * ((phi_1d - phi_mean[:, None, :]) ** 2)).sum(dim=1)
        phi_norm = (phi_1d - phi_mean[:, None, :]) / (kw[None, :] * torch.sqrt(phi_var + 1.0e-6))[:, None, :]

        phase = phi_norm.unsqueeze(-1) * self.pot_freqs_1d[None, None, None, :]
        psi_cos = torch.cos(phase) * self.pot_sqrt_w_1d[None, None, None, :]
        psi_sin = torch.sin(phase) * self.pot_sqrt_w_1d[None, None, None, :]

        u_sten = torch.cat([u_b / us, (u_p1 - u_m1) / dus, (u_p1 - 2.0 * u_b + u_m1) / d2us], dim=-1)
        val_in = torch.cat([x0_sten, xd_sten, u_sten], dim=-1)
        val_zero = torch.cat([x0_sten, x0_sten, torch.zeros_like(u_sten)], dim=-1)
        v_feat = self.pot_value_mlp(val_in) - self.pot_value_mlp(val_zero)
        v_weighted = v_feat * norm_w[None, :, None]

        c_cos = torch.einsum("bshr,bsh->bhr", psi_cos, v_weighted)
        c_sin = torch.einsum("bshr,bsh->bhr", psi_sin, v_weighted)
        spec_agg = torch.einsum("bshr,bhr->bsh", psi_cos, c_cos) + torch.einsum("bshr,bhr->bsh", psi_sin, c_sin)
        agg = torch.cat([v_feat, spec_agg], dim=-1)

        z_out = self.pot_readout_mlp.centered_forward(agg)
        r_nl = self.pot_r_out_scale * (sqrt_norm_w[None, :, None] * z_out)
        return 0.5 * (r_nl ** 2).sum(dim=(1, 2)) + 0.5 * (self.pot_floor_stiff[None, :] * (q_batch ** 2)).sum(dim=1)

    def predict_full_field(self, u_b):
        """Predict full 1,344-node continuous displacement field u(X) from boundary displacements u_b."""
        bsz = u_b.shape[0]
        norm_int = self.coordinates[self.interior_nodes] / self.geom_coord_scale
        norm_out = self.coordinates[self.outer_nodes] / self.geom_coord_scale

        q_feat = self.field_query_coord_mlp(norm_int)
        s_feat = self.field_source_coord_mlp(norm_out)
        q_mean, s_mean = q_feat.mean(dim=0), s_feat.mean(dim=0)
        pair_ms = ((q_feat - q_mean) ** 2).mean(dim=0) + ((s_feat - s_mean) ** 2).mean(dim=0) + (q_mean - s_mean) ** 2
        kw = 0.65 + (2.20 - 0.65) * torch.sigmoid(self.field_kernel_width_logit)
        scale = kw * torch.sqrt(pair_ms + 1.0e-8)
        center = 0.5 * (q_mean + s_mean)

        q_phase = ((q_feat - center) / scale).unsqueeze(-1) * self.field_freqs[None, None, :]
        s_phase = ((s_feat - center) / scale).unsqueeze(-1) * self.field_freqs[None, None, :]
        q_cos, q_sin = torch.cos(q_phase) * self.field_sqrt_w, torch.sin(q_phase) * self.field_sqrt_w
        s_cos, s_sin = torch.cos(s_phase) * self.field_sqrt_w, torch.sin(s_phase) * self.field_sqrt_w

        src_val = self.field_disp_encoder.centered_forward(u_b / self.geom_disp_scale) / float(FIELD_HEADS)
        c_coeff = torch.einsum("shr,bsh->bhr", s_cos, src_val)
        s_coeff = torch.einsum("shr,bsh->bhr", s_sin, src_val)
        agg = torch.einsum("qhr,bhr->bqh", q_cos, c_coeff) + torch.einsum("qhr,bhr->bqh", q_sin, s_coeff)
        res = self.field_readout.centered_forward(agg) * self.geom_disp_scale

        u_int_lin = (u_b.reshape(bsz, -1) @ self.harmonic_lift.T).reshape(bsz, -1, 2)
        u_full = torch.zeros(bsz, self.coordinates.shape[0], 2, dtype=u_b.dtype, device=u_b.device)
        u_full[:, self.outer_nodes, :] = u_b
        u_full[:, self.interior_nodes, :] = u_int_lin + res
        return u_full

    def forward(self, q_batch):
        """End-to-end single-ring forward pass: modal coordinate q -> (r_aux, u_b, energy, u_full)."""
        u_b, r_aux = self.decode_boundary_u(q_batch)
        energy = self.predict_energy(q_batch, u_b)
        u_full = self.predict_full_field(u_b)
        return r_aux, u_b, energy, u_full


def parameter_count(model):
    """Count total scalar trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
