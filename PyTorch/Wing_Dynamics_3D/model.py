# Authors: Haolin Li, Chuanjie Cui, Yuyang Miao, Jinshuai Bai, Yuantong Gu, Weiqiu Chen
# Date: 2026-12-10
# Description: Define the PyTorch 3D causal spatiotemporal MIKA operator for wing-box shell dynamics.

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

###############################################################################
# Model hyperparameters
###############################################################################

NUMBER_OF_HEADS = 96
SPECTRAL_RANK = 24
MAP_WIDTH = 192
MAP_LAYERS = 2
PRESSURE_WIDTH = 192
PRESSURE_LAYERS = 2
U_READOUT_WIDTH = 224
U_READOUT_LAYERS = 3
EPS_READOUT_WIDTH = 192
EPS_READOUT_LAYERS = 2

SIGMA_MIN = 0.08
SIGMA_MAX = 2.50
SIGMA_INIT_MIN = 0.12
SIGMA_INIT_MAX = 1.80
FREQ_INIT_MIN_HZ = 0.60
FREQ_INIT_MAX_HZ = 48.0
DAMPING_ZETA_INIT = 0.035
TIME_CHUNK_STEPS = 23
STRAIN_TRUNK_GRAD_SCALE = 0.15
PAIR_RMS_EPS = 1e-8


###############################################################################
# Exact-GELU residual MLP, analytical spatial Jacobian, and Ricker quadrature
###############################################################################

def ricker_frequencies(rank=SPECTRAL_RANK):
    """Positive Gauss-Hermite frequencies and weights for the signed Ricker wavelet."""
    nodes, weights = np.polynomial.hermite.hermgauss(2 * rank)
    pos = nodes > 0.0
    nodes, weights = nodes[pos], weights[pos]
    freqs = (np.sqrt(2.0) * nodes).astype(np.float32)
    spec_w = 4.0 * weights * (nodes ** 2) / np.sqrt(np.pi)
    spec_w = (spec_w / np.sum(spec_w, dtype=np.float64)).astype(np.float32)
    return torch.from_numpy(freqs), torch.from_numpy(np.sqrt(spec_w))


def _d_gelu_exact(x):
    """Analytical derivative of exact erf-based GELU."""
    return 0.5 * (1.0 + torch.erf(x * 0.7071067811865475)) + x * torch.exp(-0.5 * x * x) * 0.3989422804014327


def _scale_grad(x, scale):
    """Scale backward gradient without altering forward values."""
    return x.detach() + scale * (x - x.detach())


class ExactGeluResMLP(nn.Module):
    """Residual exact-GELU MLP supporting zero-centered evaluation and analytical 3D Jacobian."""

    def __init__(self, in_dim, out_dim, width, hidden_layers, out_scale=1.0, with_output_bias=True):
        super().__init__()
        self.input_linear = nn.Linear(in_dim, width)
        self.hidden = nn.ModuleList([nn.Linear(width, width) for _ in range(hidden_layers)])
        self.output_linear = nn.Linear(width, out_dim, bias=with_output_bias)

        for layer in [self.input_linear, *self.hidden]:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.xavier_uniform_(self.output_linear.weight, gain=out_scale)
        if with_output_bias:
            nn.init.zeros_(self.output_linear.bias)

    def forward(self, x):
        h = F.gelu(self.input_linear(x), approximate="none")
        for layer in self.hidden:
            h = h + F.gelu(layer(h), approximate="none")
        return self.output_linear(h)

    def centered_forward(self, x):
        z0 = torch.zeros((1, x.shape[-1]), dtype=x.dtype, device=x.device)
        b0 = self.forward(z0).view((1,) * (x.ndim - 1) + (-1,))
        return self.forward(x) - b0

    def forward_with_jac(self, x, grad_scale=1.0):
        """Evaluate MLP on (N, 3) together with its analytical spatial Jacobian (N, 3, Out)."""
        w0 = _scale_grad(self.input_linear.weight, grad_scale)
        b0 = _scale_grad(self.input_linear.bias, grad_scale)
        u0 = F.linear(x, w0, b0)
        h = F.gelu(u0, approximate="none")
        dh = w0.T.unsqueeze(0) * _d_gelu_exact(u0).unsqueeze(1)

        for layer in self.hidden:
            wl = _scale_grad(layer.weight, grad_scale)
            bl = _scale_grad(layer.bias, grad_scale)
            ul = F.linear(h, wl, bl)
            h = h + F.gelu(ul, approximate="none")
            dh = dh + torch.matmul(dh, wl.T) * _d_gelu_exact(ul).unsqueeze(1)

        wo = _scale_grad(self.output_linear.weight, grad_scale)
        bo = _scale_grad(self.output_linear.bias, grad_scale) if self.output_linear.bias is not None else None
        y = F.linear(h, wo, bo)
        dy = torch.matmul(dh, wo.T)
        return y, dy

    def forward_scaled_grad(self, x, grad_scale=1.0):
        """Evaluate MLP with scaled backward gradients on its parameters."""
        h = F.gelu(
            F.linear(x, _scale_grad(self.input_linear.weight, grad_scale), _scale_grad(self.input_linear.bias, grad_scale)),
            approximate="none",
        )
        for layer in self.hidden:
            ul = F.linear(h, _scale_grad(layer.weight, grad_scale), _scale_grad(layer.bias, grad_scale))
            h = h + F.gelu(ul, approximate="none")
        bo = _scale_grad(self.output_linear.bias, grad_scale) if self.output_linear.bias is not None else None
        return F.linear(h, _scale_grad(self.output_linear.weight, grad_scale), bo)


###############################################################################
# Causal Duhamel exponential propagator and spatiotemporal MIKA operator
###############################################################################

def _complex_phi_functions(z_re, z_im):
    """Taylor-safe complex exponential integrator weights phi0, phi1, phi2 in real float32 pairs."""
    ez = torch.exp(z_re)
    p0_re, p0_im = ez * torch.cos(z_im), ez * torch.sin(z_im)

    r2 = z_re * z_re + z_im * z_im
    small = r2 < (0.06 * 0.06)
    safe_r2 = torch.where(small, torch.ones_like(r2), r2)

    z2_re, z2_im = z_re * z_re - z_im * z_im, 2.0 * z_re * z_im
    z3_re, z3_im = z2_re * z_re - z2_im * z_im, z2_re * z_im + z2_im * z_re

    num1_re, num1_im = p0_re - 1.0, p0_im
    ex1_re = (num1_re * z_re + num1_im * z_im) / safe_r2
    ex1_im = (num1_im * z_re - num1_re * z_im) / safe_r2
    tay1_re = 1.0 + 0.5 * z_re + (1.0 / 6.0) * z2_re + (1.0 / 24.0) * z3_re
    tay1_im = 0.5 * z_im + (1.0 / 6.0) * z2_im + (1.0 / 24.0) * z3_im
    p1_re = torch.where(small, tay1_re, ex1_re)
    p1_im = torch.where(small, tay1_im, ex1_im)

    safe_r4 = safe_r2 * safe_r2
    num2_re, num2_im = p0_re - 1.0 - z_re, p0_im - z_im
    ex2_re = (num2_re * z2_re + num2_im * z2_im) / safe_r4
    ex2_im = (num2_im * z2_re - num2_re * z2_im) / safe_r4
    tay2_re = 0.5 + (1.0 / 6.0) * z_re + (1.0 / 24.0) * z2_re + (1.0 / 120.0) * z3_re
    tay2_im = (1.0 / 6.0) * z_im + (1.0 / 24.0) * z2_im + (1.0 / 120.0) * z3_im
    p2_re = torch.where(small, tay2_re, ex2_re)
    p2_im = torch.where(small, tay2_im, ex2_im)
    return (p0_re, p0_im), (p1_re, p1_im), (p2_re, p2_im)


class CausalSpacetimeMIKA(nn.Module):
    """3D 96-head R24 causal damped-Duhamel spatiotemporal MIKA neural operator."""

    def __init__(self):
        super().__init__()
        sig_init = np.geomspace(SIGMA_INIT_MIN, SIGMA_INIT_MAX, NUMBER_OF_HEADS).astype(np.float32)
        prob = np.clip((sig_init - SIGMA_MIN) / (SIGMA_MAX - SIGMA_MIN), 1e-4, 1.0 - 1e-4)
        sigma_logit = np.log(prob / (1.0 - prob)).astype(np.float32)

        f_grid = np.geomspace(FREQ_INIT_MIN_HZ, FREQ_INIT_MAX_HZ, NUMBER_OF_HEADS, dtype=np.float64)[:, None]
        r_mod = np.linspace(0.75, 1.35, SPECTRAL_RANK, dtype=np.float64)[None, :]
        omega_init = 2.0 * np.pi * f_grid * r_mod
        gamma_init = np.maximum(DAMPING_ZETA_INIT * omega_init, 0.25)

        def _softplus_inv(y):
            y64 = np.maximum(np.asarray(y, dtype=np.float64), 0.05)
            return np.where(y64 > 20.0, y64 + np.log1p(-np.exp(-y64)), np.log(np.expm1(np.minimum(y64, 20.0)))).astype(np.float32)

        self.W_p = ExactGeluResMLP(4, NUMBER_OF_HEADS, PRESSURE_WIDTH, PRESSURE_LAYERS, with_output_bias=False)
        self.M_s = ExactGeluResMLP(3, NUMBER_OF_HEADS, MAP_WIDTH, MAP_LAYERS, with_output_bias=False)
        self.M_q = ExactGeluResMLP(3, NUMBER_OF_HEADS, MAP_WIDTH, MAP_LAYERS, with_output_bias=True)
        self.sigma_logit = nn.Parameter(torch.from_numpy(sigma_logit))
        self.W_u = ExactGeluResMLP(NUMBER_OF_HEADS, 3, U_READOUT_WIDTH, U_READOUT_LAYERS, out_scale=0.1, with_output_bias=False)
        self.W_eps = ExactGeluResMLP(3 * NUMBER_OF_HEADS + 11, 4, EPS_READOUT_WIDTH, EPS_READOUT_LAYERS, out_scale=0.1, with_output_bias=False)

        self.raw_omega = nn.Parameter(torch.from_numpy(_softplus_inv(omega_init - 0.50)))
        self.raw_gamma = nn.Parameter(torch.from_numpy(_softplus_inv(gamma_init - 0.05)))
        self.gain_re = nn.Parameter(0.5 + 0.15 * torch.randn(NUMBER_OF_HEADS, SPECTRAL_RANK))
        self.gain_im = nn.Parameter(0.15 * torch.randn(NUMBER_OF_HEADS, SPECTRAL_RANK))
        self.gain_inst = nn.Parameter(torch.full((NUMBER_OF_HEADS,), 0.25, dtype=torch.float32))
        self.preload_ratio = nn.Parameter(torch.ones(NUMBER_OF_HEADS, SPECTRAL_RANK, dtype=torch.float32))

        freqs, sqrt_w = ricker_frequencies(SPECTRAL_RANK)
        self.register_buffer("freqs", freqs, persistent=False)
        self.register_buffer("sqrt_w", sqrt_w, persistent=False)

    def _duhamel_series(self, c_ser, p0_re, p0_im, w0_re, w0_im, w1_re, w1_im):
        sr = self.preload_ratio.unsqueeze(0) * c_ser[:, 0, :, :]
        si = torch.zeros_like(sr)
        b_re = w0_re.unsqueeze(0) * c_ser[:, :-1] + w1_re.unsqueeze(0) * c_ser[:, 1:]
        b_im = w0_im.unsqueeze(0) * c_ser[:, :-1] + w1_im.unsqueeze(0) * c_ser[:, 1:]

        st_re, st_im = [sr], [si]
        for k in range(b_re.shape[1]):
            p0r, p0i = p0_re[k].unsqueeze(0), p0_im[k].unsqueeze(0)
            nsr = p0r * sr - p0i * si + b_re[:, k]
            nsi = p0r * si + p0i * sr + b_im[:, k]
            sr, si = nsr, nsi
            st_re.append(sr)
            st_im.append(si)

        sg_re = torch.stack(st_re, dim=1)
        sg_im = torch.stack(st_im, dim=1)
        return (
            self.gain_re[None, None, :, :] * sg_re
            + self.gain_im[None, None, :, :] * sg_im
            + self.gain_inst[None, None, :, None] * c_ser
        )

    def forward(self, pressures_norm, skin_coords_norm, skin_normals, skin_area_w,
                t_grid_s, nodes_norm, quad_coords_norm, quad_e0, quad_cond, dnorm_dphys):
        """Predict normalized displacement u (B, Nt, Nq, 3) and shell outer strain eps4 (B, Nt, Ne, 4)."""
        # 1. Fixed reference-wing anchor statistics
        anc_q = self.M_q(nodes_norm)
        anc_s = self.M_s(skin_coords_norm)
        mu_q, mu_s = anc_q.mean(dim=0), anc_s.mean(dim=0)
        pair_ms = ((anc_q - mu_q) ** 2).mean(dim=0) + ((anc_s - mu_s) ** 2).mean(dim=0) + (mu_q - mu_s) ** 2
        sigma = SIGMA_MIN + (SIGMA_MAX - SIGMA_MIN) * torch.sigmoid(self.sigma_logit)
        scale = sigma * torch.sqrt(pair_ms + PAIR_RMS_EPS)
        center = 0.5 * (mu_q + mu_s)

        # 2. Spatial source projection across time chunks
        ph_s = ((anc_s - center) / scale).unsqueeze(-1) * self.freqs[None, None, :]
        src_cos, src_sin = torch.cos(ph_s) * self.sqrt_w, torch.sin(ph_s) * self.sqrt_w

        b_sz, nt, _ = pressures_norm.shape
        c_cos_list, c_sin_list = [], []

        def _proj_chunk(p_blk):
            feat_in = torch.cat([p_blk.unsqueeze(-1) * skin_normals[None, None, :, :], p_blk.unsqueeze(-1)], dim=-1)
            f_hs = self.W_p.centered_forward(feat_in) * skin_area_w[None, None, :, None]
            return torch.einsum("shr,bcsh->bchr", src_cos, f_hs), torch.einsum("shr,bcsh->bchr", src_sin, f_hs)

        for t0 in range(0, nt, TIME_CHUNK_STEPS):
            p_blk = pressures_norm[:, t0 : min(nt, t0 + TIME_CHUNK_STEPS)]
            cc, cs = checkpoint(_proj_chunk, p_blk, use_reentrant=False) if torch.is_grad_enabled() else _proj_chunk(p_blk)
            c_cos_list.append(cc)
            c_sin_list.append(cs)
        c_cos = torch.cat(c_cos_list, dim=1)
        c_sin = torch.cat(c_sin_list, dim=1)

        # 3. Causal damped-oscillator Duhamel time integration (tau <= t)
        lam_re = -(F.softplus(self.raw_gamma) + 0.05)
        lam_im = F.softplus(self.raw_omega) + 0.50
        dt = t_grid_s[1:] - t_grid_s[:-1]
        z_re = dt[:, None, None] * lam_re.unsqueeze(0)
        z_im = dt[:, None, None] * lam_im.unsqueeze(0)
        (p0_re, p0_im), (p1_re, p1_im), (p2_re, p2_im) = _complex_phi_functions(z_re, z_im)

        d12_re, d12_im = p1_re - p2_re, p1_im - p2_im
        w0_re = -(z_re * d12_re - z_im * d12_im)
        w0_im = -(z_re * d12_im + z_im * d12_re)
        w1_re = -(z_re * p2_re - z_im * p2_im)
        w1_im = -(z_re * p2_im + z_im * p2_re)

        h_cos = self._duhamel_series(c_cos, p0_re, p0_im, w0_re, w0_im, w1_re, w1_im)
        h_sin = self._duhamel_series(c_sin, p0_re, p0_im, w0_re, w0_im, w1_re, w1_im)

        # 4. Displacement & local tangent-frame strain spatial bases
        ph_qu = ((anc_q - center) / scale).unsqueeze(-1) * self.freqs[None, None, :]
        qu_cos, qu_sin = torch.cos(ph_qu) * self.sqrt_w, torch.sin(ph_qu) * self.sqrt_w

        aq_e = self.M_q.forward_scaled_grad(nodes_norm, STRAIN_TRUNK_GRAD_SCALE)
        as_e = self.M_s.forward_scaled_grad(skin_coords_norm, STRAIN_TRUNK_GRAD_SCALE)
        sig_eps = _scale_grad(self.sigma_logit, STRAIN_TRUNK_GRAD_SCALE)
        mu_qe, mu_se = aq_e.mean(dim=0), as_e.mean(dim=0)
        pms_e = ((aq_e - mu_qe) ** 2).mean(dim=0) + ((as_e - mu_se) ** 2).mean(dim=0) + (mu_qe - mu_se) ** 2
        scale_e = (SIGMA_MIN + (SIGMA_MAX - SIGMA_MIN) * torch.sigmoid(sig_eps)) * torch.sqrt(pms_e + PAIR_RMS_EPS)
        cent_e = 0.5 * (mu_qe + mu_se)

        raw_qe, d_raw_qe = self.M_q.forward_with_jac(quad_coords_norm, STRAIN_TRUNK_GRAD_SCALE)
        z_qe = (raw_qe - cent_e) / scale_e
        dz_dx = (d_raw_qe / scale_e[None, None, :]) * (dnorm_dphys[None, :, None] * 4.0)
        ph_qe = z_qe.unsqueeze(-1) * self.freqs[None, None, :]
        qe_cos, qe_sin = torch.cos(ph_qe) * self.sqrt_w, torch.sin(ph_qe) * self.sqrt_w
        dqe_cos = -torch.sin(ph_qe) * (self.sqrt_w * self.freqs)[None, None, :]
        dqe_sin = torch.cos(ph_qe) * (self.sqrt_w * self.freqs)[None, None, :]
        dz_de1 = torch.einsum("ed,edh->eh", quad_e0[:, 0, :], dz_dx)
        dz_de2 = torch.einsum("ed,edh->eh", quad_e0[:, 1, :], dz_dx)

        hc_e_all = _scale_grad(h_cos, STRAIN_TRUNK_GRAD_SCALE)
        hs_e_all = _scale_grad(h_sin, STRAIN_TRUNK_GRAD_SCALE)

        w_in_e = self.W_eps.input_linear.weight
        cond_proj = F.linear(quad_cond, w_in_e[:, 3 * NUMBER_OF_HEADS :], self.W_eps.input_linear.bias)
        ref_h = F.gelu(cond_proj, approximate="none")
        for layer in self.W_eps.hidden:
            ref_h = ref_h + F.gelu(layer(ref_h), approximate="none")
        ref_zero_eps = self.W_eps.output_linear(ref_h)

        def _decode_chunk(hcu, hsu, hce, hse):
            g_u = torch.einsum("qhr,bchr->bcqh", qu_cos, hcu) + torch.einsum("qhr,bchr->bcqh", qu_sin, hsu)
            u_blk = self.W_u.centered_forward(g_u)

            g_e = torch.einsum("ehr,bchr->bceh", qe_cos, hce) + torch.einsum("ehr,bchr->bceh", qe_sin, hse)
            dg_dz = torch.einsum("ehr,bchr->bceh", dqe_cos, hce) + torch.einsum("ehr,bchr->bceh", dqe_sin, hse)
            dg1 = dg_dz * dz_de1[None, None, :, :]
            dg2 = dg_dz * dz_de2[None, None, :, :]

            u0 = (
                F.linear(g_e, w_in_e[:, :NUMBER_OF_HEADS])
                + F.linear(dg1, w_in_e[:, NUMBER_OF_HEADS : 2 * NUMBER_OF_HEADS])
                + F.linear(dg2, w_in_e[:, 2 * NUMBER_OF_HEADS : 3 * NUMBER_OF_HEADS])
                + cond_proj[None, None, :, :]
            )
            he = F.gelu(u0, approximate="none")
            for layer in self.W_eps.hidden:
                he = he + F.gelu(layer(he), approximate="none")
            eps_blk = self.W_eps.output_linear(he) - ref_zero_eps[None, None, :, :]
            return u_blk, eps_blk

        u_list, eps_list = [], []
        for t0 in range(0, nt, TIME_CHUNK_STEPS):
            t1 = min(nt, t0 + TIME_CHUNK_STEPS)
            hcu, hsu = h_cos[:, t0:t1], h_sin[:, t0:t1]
            hce, hse = hc_e_all[:, t0:t1], hs_e_all[:, t0:t1]
            ub, eb = (
                checkpoint(_decode_chunk, hcu, hsu, hce, hse, use_reentrant=False)
                if torch.is_grad_enabled()
                else _decode_chunk(hcu, hsu, hce, hse)
            )
            u_list.append(ub)
            eps_list.append(eb)

        return torch.cat(u_list, dim=1), torch.cat(eps_list, dim=1)


def parameter_count(model):
    """Count total scalar trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
