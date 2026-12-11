# Authors: Haolin Li, Chuanjie Cui, Yuyang Miao, Jinshuai Bai, Yuantong Gu, Weiqiu Chen
# Date: 2026-12-10
# Description: Define the 3D causal spatiotemporal MIKA operator for wing-box shell dynamics.

import jax
import jax.numpy as jnp
import numpy as np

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
# Residual MLP, analytical Jacobian, and spectral Ricker quadrature
###############################################################################

def glorot(key, in_dim, out_dim, scale=1.0):
    """Initialize a float32 weight matrix with Glorot uniform sampling."""
    limit = scale * np.sqrt(6.0 / (in_dim + out_dim))
    return jax.random.uniform(key, (in_dim, out_dim), minval=-limit, maxval=limit, dtype=jnp.float32)


def init_res_mlp(key, in_dim, out_dim, width, hidden_layers, out_scale=1.0, with_output_bias=True):
    """Initialize a residual GELU MLP."""
    keys = iter(jax.random.split(key, hidden_layers + 2))
    params = {
        "input_weight": glorot(next(keys), in_dim, width),
        "input_bias": jnp.zeros((width,), dtype=jnp.float32),
        "hidden": [
            {
                "weight": glorot(next(keys), width, width),
                "bias": jnp.zeros((width,), dtype=jnp.float32),
            }
            for _ in range(hidden_layers)
        ],
        "output_weight": glorot(next(keys), width, out_dim, scale=out_scale),
    }
    if with_output_bias:
        params["output_bias"] = jnp.zeros((out_dim,), dtype=jnp.float32)
    return params


def _d_gelu(x):
    """Analytical derivative of exact erf-based GELU."""
    inv_sqrt2 = jnp.asarray(0.7071067811865475, dtype=x.dtype)
    inv_sqrt2pi = jnp.asarray(0.3989422804014327, dtype=x.dtype)
    return 0.5 * (1.0 + jax.scipy.special.erf(x * inv_sqrt2)) + x * jnp.exp(-0.5 * x * x) * inv_sqrt2pi


def apply_res_mlp(params, x):
    """Evaluate a residual GELU MLP."""
    h = jax.nn.gelu(x @ params["input_weight"] + params["input_bias"], approximate=False)
    for layer in params["hidden"]:
        h = h + jax.nn.gelu(h @ layer["weight"] + layer["bias"], approximate=False)
    y = h @ params["output_weight"]
    if "output_bias" in params:
        y = y + params["output_bias"]
    return y


def apply_res_mlp_with_jac(params, x):
    """Evaluate a residual GELU MLP on (N, 3) together with its analytical spatial Jacobian (N, 3, H)."""
    u0 = x @ params["input_weight"] + params["input_bias"]
    h = jax.nn.gelu(u0, approximate=False)
    dh = params["input_weight"][None, :, :] * _d_gelu(u0)[:, None, :]
    for layer in params["hidden"]:
        ul = h @ layer["weight"] + layer["bias"]
        h = h + jax.nn.gelu(ul, approximate=False)
        dh = dh + jnp.matmul(dh, layer["weight"]) * _d_gelu(ul)[:, None, :]
    y = h @ params["output_weight"]
    if "output_bias" in params:
        y = y + params["output_bias"]
    dy = jnp.matmul(dh, params["output_weight"])
    return y, dy


def centered_res_mlp(params, x):
    """Evaluate MLP(x) - MLP(0) so zero aerodynamic forcing maps identically to zero."""
    b0 = apply_res_mlp(params, jnp.zeros((1, x.shape[-1]), dtype=x.dtype))
    return apply_res_mlp(params, x) - jnp.reshape(b0, (1,) * (x.ndim - 1) + (-1,))


def ricker_frequencies(rank=SPECTRAL_RANK):
    """Compute positive Gauss-Hermite frequencies and weights for the signed Ricker wavelet."""
    nodes, weights = np.polynomial.hermite.hermgauss(2 * rank)
    pos = nodes > 0.0
    nodes = nodes[pos]
    weights = weights[pos]
    freqs = (np.sqrt(2.0) * nodes).astype(np.float32)
    spec_w = 4.0 * weights * (nodes ** 2) / np.sqrt(np.pi)
    spec_w = (spec_w / np.sum(spec_w, dtype=np.float64)).astype(np.float32)
    return jnp.asarray(freqs), jnp.sqrt(jnp.asarray(spec_w))


###############################################################################
# Causal Duhamel exponential propagator helpers
###############################################################################

def _complex_phi_functions(z_re, z_im):
    """Taylor-safe complex exponential integrator weights phi0, phi1, phi2 in pure real float32 pairs."""
    ez = jnp.exp(z_re)
    p0_re = ez * jnp.cos(z_im)
    p0_im = ez * jnp.sin(z_im)

    r2 = z_re * z_re + z_im * z_im
    small = r2 < (0.06 * 0.06)
    safe_r2 = jnp.where(small, 1.0, r2)

    z2_re = z_re * z_re - z_im * z_im
    z2_im = 2.0 * z_re * z_im
    z3_re = z2_re * z_re - z2_im * z_im
    z3_im = z2_re * z_im + z2_im * z_re

    num1_re, num1_im = p0_re - 1.0, p0_im
    ex1_re = (num1_re * z_re + num1_im * z_im) / safe_r2
    ex1_im = (num1_im * z_re - num1_re * z_im) / safe_r2
    tay1_re = 1.0 + 0.5 * z_re + (1.0 / 6.0) * z2_re + (1.0 / 24.0) * z3_re
    tay1_im = 0.5 * z_im + (1.0 / 6.0) * z2_im + (1.0 / 24.0) * z3_im
    p1_re = jnp.where(small, tay1_re, ex1_re)
    p1_im = jnp.where(small, tay1_im, ex1_im)

    safe_r4 = safe_r2 * safe_r2
    num2_re, num2_im = p0_re - 1.0 - z_re, p0_im - z_im
    ex2_re = (num2_re * z2_re + num2_im * z2_im) / safe_r4
    ex2_im = (num2_im * z2_re - num2_re * z2_im) / safe_r4
    tay2_re = 0.5 + (1.0 / 6.0) * z_re + (1.0 / 24.0) * z2_re + (1.0 / 120.0) * z3_re
    tay2_im = (1.0 / 6.0) * z_im + (1.0 / 24.0) * z2_im + (1.0 / 120.0) * z3_im
    p2_re = jnp.where(small, tay2_re, ex2_re)
    p2_im = jnp.where(small, tay2_im, ex2_im)
    return (p0_re, p0_im), (p1_re, p1_im), (p2_re, p2_im)


def _scale_grad(x, scale):
    stopped = jax.lax.stop_gradient(x)
    return stopped + jnp.asarray(scale, dtype=x.dtype) * (x - stopped)


###############################################################################
# Causal Spatiotemporal MIKA initialization and forward pass
###############################################################################

def init_model(seed=20261201):
    """Initialize the 96-head R24 causal damped-Duhamel spatiotemporal MIKA operator."""
    root_key = jax.random.key(seed) if hasattr(jax.random, "key") else jax.random.PRNGKey(seed)
    init_key = jax.random.split(root_key)[0]
    k_chart, _, k_wp, k_wu, k_we, k_gain = jax.random.split(init_key, 6)

    m_q = init_res_mlp(k_chart, 3, NUMBER_OF_HEADS, MAP_WIDTH, MAP_LAYERS, with_output_bias=True)
    m_s = init_res_mlp(k_chart, 3, NUMBER_OF_HEADS, MAP_WIDTH, MAP_LAYERS, with_output_bias=False)

    sig_init = np.geomspace(SIGMA_INIT_MIN, SIGMA_INIT_MAX, NUMBER_OF_HEADS).astype(np.float32)
    prob = np.clip((sig_init - SIGMA_MIN) / (SIGMA_MAX - SIGMA_MIN), 1e-4, 1.0 - 1e-4)
    sigma_logit = jnp.asarray(np.log(prob / (1.0 - prob)), dtype=jnp.float32)

    f_grid = np.geomspace(FREQ_INIT_MIN_HZ, FREQ_INIT_MAX_HZ, NUMBER_OF_HEADS, dtype=np.float64)[:, None]
    r_mod = np.linspace(0.75, 1.35, SPECTRAL_RANK, dtype=np.float64)[None, :]
    omega_init = 2.0 * np.pi * f_grid * r_mod
    gamma_init = np.maximum(DAMPING_ZETA_INIT * omega_init, 0.25)

    def _softplus_inv(y):
        y64 = np.maximum(np.asarray(y, dtype=np.float64), 0.05)
        return np.where(y64 > 20.0, y64 + np.log1p(-np.exp(-y64)), np.log(np.expm1(np.minimum(y64, 20.0)))).astype(np.float32)

    g_noise = 0.15 * jax.random.normal(k_gain, (2, NUMBER_OF_HEADS, SPECTRAL_RANK), dtype=jnp.float32)

    return {
        "W_p": init_res_mlp(k_wp, 4, NUMBER_OF_HEADS, PRESSURE_WIDTH, PRESSURE_LAYERS, with_output_bias=False),
        "M_s": m_s,
        "M_q": m_q,
        "sigma_logit": sigma_logit,
        "W_u": init_res_mlp(k_wu, NUMBER_OF_HEADS, 3, U_READOUT_WIDTH, U_READOUT_LAYERS, out_scale=0.1, with_output_bias=False),
        "W_eps": init_res_mlp(k_we, 3 * NUMBER_OF_HEADS + 11, 4, EPS_READOUT_WIDTH, EPS_READOUT_LAYERS, out_scale=0.1, with_output_bias=False),
        "tilde_gamma": {
            "raw_omega": jnp.asarray(_softplus_inv(omega_init - 0.50)),
            "raw_gamma": jnp.asarray(_softplus_inv(gamma_init - 0.05)),
            "gain_re": jnp.ones((NUMBER_OF_HEADS, SPECTRAL_RANK), dtype=jnp.float32) * 0.5 + g_noise[0],
            "gain_im": g_noise[1],
            "gain_inst": jnp.full((NUMBER_OF_HEADS,), 0.25, dtype=jnp.float32),
            "preload_ratio": jnp.ones((NUMBER_OF_HEADS, SPECTRAL_RANK), dtype=jnp.float32),
        },
    }


def forward(
    params,
    pressures_norm,
    skin_coords_norm,
    skin_normals,
    skin_area_w,
    t_grid_s,
    nodes_norm,
    quad_coords_norm,
    quad_e0,
    quad_cond,
    dnorm_dphys,
):
    """Predict normalized displacement u (B, Nt, Nq, 3) and shell outer strain eps4 (B, Nt, Ne, 4)."""
    freqs, sqrt_w = ricker_frequencies(SPECTRAL_RANK)

    # 1. Fixed reference-wing anchor statistics
    anc_q = apply_res_mlp(params["M_q"], nodes_norm)
    anc_s = apply_res_mlp(params["M_s"], skin_coords_norm)
    mu_q, mu_s = jnp.mean(anc_q, axis=0), jnp.mean(anc_s, axis=0)
    pair_ms = jnp.mean((anc_q - mu_q) ** 2, axis=0) + jnp.mean((anc_s - mu_s) ** 2, axis=0) + (mu_q - mu_s) ** 2
    sigma = SIGMA_MIN + (SIGMA_MAX - SIGMA_MIN) * jax.nn.sigmoid(params["sigma_logit"])
    scale = sigma * jnp.sqrt(pair_ms + PAIR_RMS_EPS)
    center = 0.5 * (mu_q + mu_s)

    # 2. Spatial source projection across time chunks
    z_s = (anc_s - center) / scale
    ph_s = z_s[:, :, None] * freqs[None, None, :]
    src_cos, src_sin = jnp.cos(ph_s) * sqrt_w, jnp.sin(ph_s) * sqrt_w

    b_sz, nt, ns = pressures_norm.shape
    chunk = min(TIME_CHUNK_STEPS, nt)
    pad_t = (chunk - (nt % chunk)) % chunk
    p_pad = jnp.pad(pressures_norm, ((0, 0), (0, pad_t), (0, 0))) if pad_t > 0 else pressures_norm
    n_ch = p_pad.shape[1] // chunk
    p_chunks = jnp.swapaxes(p_pad.reshape(b_sz, n_ch, chunk, ns), 0, 1)

    @jax.checkpoint
    def _proj_chunk(p_blk):
        feat_in = jnp.concatenate([p_blk[..., None] * skin_normals[None, None, :, :], p_blk[..., None]], axis=-1)
        f_hs = centered_res_mlp(params["W_p"], feat_in) * skin_area_w[None, None, :, None]
        return jnp.einsum("shr,bcsh->bchr", src_cos, f_hs), jnp.einsum("shr,bcsh->bchr", src_sin, f_hs)

    c_cos_ch, c_sin_ch = jax.lax.map(_proj_chunk, p_chunks)
    c_cos = jnp.swapaxes(c_cos_ch, 0, 1).reshape(b_sz, n_ch * chunk, NUMBER_OF_HEADS, SPECTRAL_RANK)[:, :nt]
    c_sin = jnp.swapaxes(c_sin_ch, 0, 1).reshape(b_sz, n_ch * chunk, NUMBER_OF_HEADS, SPECTRAL_RANK)[:, :nt]

    # 3. Causal damped-oscillator Duhamel time integration (tau <= t)
    tg = params["tilde_gamma"]
    lam_re = -(jax.nn.softplus(tg["raw_gamma"]) + 0.05)
    lam_im = jax.nn.softplus(tg["raw_omega"]) + 0.50
    dt = t_grid_s[1:] - t_grid_s[:-1]
    z_re = dt[:, None, None] * lam_re[None, :, :]
    z_im = dt[:, None, None] * lam_im[None, :, :]
    (p0_re, p0_im), (p1_re, p1_im), (p2_re, p2_im) = _complex_phi_functions(z_re, z_im)

    d12_re, d12_im = p1_re - p2_re, p1_im - p2_im
    w0_re = -(z_re * d12_re - z_im * d12_im)
    w0_im = -(z_re * d12_im + z_im * d12_re)
    w1_re = -(z_re * p2_re - z_im * p2_im)
    w1_im = -(z_re * p2_im + z_im * p2_re)

    def _duhamel_series(c_ser):
        s0_re = tg["preload_ratio"][None, :, :] * c_ser[:, 0, :, :]
        s0_im = jnp.zeros_like(s0_re)
        b_re = jnp.swapaxes(w0_re[None, ...] * c_ser[:, :-1] + w1_re[None, ...] * c_ser[:, 1:], 0, 1)
        b_im = jnp.swapaxes(w0_im[None, ...] * c_ser[:, :-1] + w1_im[None, ...] * c_ser[:, 1:], 0, 1)

        def _step(carry, inp):
            sr, si = carry
            p0r, p0i, br, bi = inp
            nsr = p0r[None, ...] * sr - p0i[None, ...] * si + br
            nsi = p0r[None, ...] * si + p0i[None, ...] * sr + bi
            return (nsr, nsi), (nsr, nsi)

        _, (st_re, st_im) = jax.lax.scan(_step, (s0_re, s0_im), (p0_re, p0_im, b_re, b_im))
        sg_re = jnp.concatenate([s0_re[:, None, :, :], jnp.swapaxes(st_re, 0, 1)], axis=1)
        sg_im = jnp.concatenate([s0_im[:, None, :, :], jnp.swapaxes(st_im, 0, 1)], axis=1)
        return (
            tg["gain_re"][None, None, :, :] * sg_re
            + tg["gain_im"][None, None, :, :] * sg_im
            + tg["gain_inst"][None, None, :, None] * c_ser
        )

    h_cos = _duhamel_series(c_cos)
    h_sin = _duhamel_series(c_sin)

    # 4. Displacement & local tangent-frame strain spatial bases
    z_qu = (anc_q - center) / scale
    ph_qu = z_qu[:, :, None] * freqs[None, None, :]
    qu_cos, qu_sin = jnp.cos(ph_qu) * sqrt_w, jnp.sin(ph_qu) * sqrt_w

    mq_eps = jax.tree_util.tree_map(lambda v: _scale_grad(v, STRAIN_TRUNK_GRAD_SCALE), params["M_q"])
    ms_eps = jax.tree_util.tree_map(lambda v: _scale_grad(v, STRAIN_TRUNK_GRAD_SCALE), params["M_s"])
    sig_eps = _scale_grad(params["sigma_logit"], STRAIN_TRUNK_GRAD_SCALE)

    aq_e = apply_res_mlp(mq_eps, nodes_norm)
    as_e = apply_res_mlp(ms_eps, skin_coords_norm)
    mu_qe, mu_se = jnp.mean(aq_e, axis=0), jnp.mean(as_e, axis=0)
    pms_e = jnp.mean((aq_e - mu_qe) ** 2, axis=0) + jnp.mean((as_e - mu_se) ** 2, axis=0) + (mu_qe - mu_se) ** 2
    scale_e = (SIGMA_MIN + (SIGMA_MAX - SIGMA_MIN) * jax.nn.sigmoid(sig_eps)) * jnp.sqrt(pms_e + PAIR_RMS_EPS)
    cent_e = 0.5 * (mu_qe + mu_se)

    raw_qe, d_raw_qe = apply_res_mlp_with_jac(mq_eps, quad_coords_norm)
    z_qe = (raw_qe - cent_e) / scale_e
    dz_dx = (d_raw_qe / scale_e[None, None, :]) * (dnorm_dphys[None, :, None] * 4.0)
    ph_qe = z_qe[:, :, None] * freqs[None, None, :]
    qe_cos, qe_sin = jnp.cos(ph_qe) * sqrt_w, jnp.sin(ph_qe) * sqrt_w
    dqe_cos = -jnp.sin(ph_qe) * (sqrt_w * freqs)[None, None, :]
    dqe_sin = jnp.cos(ph_qe) * (sqrt_w * freqs)[None, None, :]
    dz_de1 = jnp.einsum("ed,edh->eh", quad_e0[:, 0, :], dz_dx)
    dz_de2 = jnp.einsum("ed,edh->eh", quad_e0[:, 1, :], dz_dx)

    hc_e_all = _scale_grad(h_cos, STRAIN_TRUNK_GRAD_SCALE)
    hs_e_all = _scale_grad(h_sin, STRAIN_TRUNK_GRAD_SCALE)

    def _pad4(arr):
        return jnp.pad(arr, ((0, 0), (0, pad_t), (0, 0), (0, 0))) if pad_t > 0 else arr

    hc_u_ch = jnp.swapaxes(_pad4(h_cos).reshape(b_sz, n_ch, chunk, NUMBER_OF_HEADS, SPECTRAL_RANK), 0, 1)
    hs_u_ch = jnp.swapaxes(_pad4(h_sin).reshape(b_sz, n_ch, chunk, NUMBER_OF_HEADS, SPECTRAL_RANK), 0, 1)
    hc_e_ch = jnp.swapaxes(_pad4(hc_e_all).reshape(b_sz, n_ch, chunk, NUMBER_OF_HEADS, SPECTRAL_RANK), 0, 1)
    hs_e_ch = jnp.swapaxes(_pad4(hs_e_all).reshape(b_sz, n_ch, chunk, NUMBER_OF_HEADS, SPECTRAL_RANK), 0, 1)

    w_in_e = params["W_eps"]["input_weight"]
    cond_proj = jnp.matmul(quad_cond, w_in_e[3 * NUMBER_OF_HEADS :]) + params["W_eps"]["input_bias"]
    ref_h = jax.nn.gelu(cond_proj, approximate=False)
    for layer in params["W_eps"]["hidden"]:
        ref_h = ref_h + jax.nn.gelu(jnp.matmul(ref_h, layer["weight"]) + layer["bias"], approximate=False)
    ref_zero_eps = jnp.matmul(ref_h, params["W_eps"]["output_weight"])

    @jax.checkpoint
    def _decode_chunk(carry_in):
        hcu, hsu, hce, hse = carry_in
        g_u = jnp.einsum("qhr,bchr->bcqh", qu_cos, hcu) + jnp.einsum("qhr,bchr->bcqh", qu_sin, hsu)
        u_blk = centered_res_mlp(params["W_u"], g_u)

        g_e = jnp.einsum("ehr,bchr->bceh", qe_cos, hce) + jnp.einsum("ehr,bchr->bceh", qe_sin, hse)
        dg_dz = jnp.einsum("ehr,bchr->bceh", dqe_cos, hce) + jnp.einsum("ehr,bchr->bceh", dqe_sin, hse)
        dg1 = dg_dz * dz_de1[None, None, :, :]
        dg2 = dg_dz * dz_de2[None, None, :, :]

        u0 = (
            jnp.matmul(g_e, w_in_e[:NUMBER_OF_HEADS])
            + jnp.matmul(dg1, w_in_e[NUMBER_OF_HEADS : 2 * NUMBER_OF_HEADS])
            + jnp.matmul(dg2, w_in_e[2 * NUMBER_OF_HEADS : 3 * NUMBER_OF_HEADS])
            + cond_proj[None, None, :, :]
        )
        he = jax.nn.gelu(u0, approximate=False)
        for layer in params["W_eps"]["hidden"]:
            he = he + jax.nn.gelu(jnp.matmul(he, layer["weight"]) + layer["bias"], approximate=False)
        eps_blk = jnp.matmul(he, params["W_eps"]["output_weight"]) - ref_zero_eps[None, None, :, :]
        return u_blk, eps_blk

    u_ch, eps_ch = jax.lax.map(_decode_chunk, (hc_u_ch, hs_u_ch, hc_e_ch, hs_e_ch))
    u_out = jnp.swapaxes(u_ch, 0, 1).reshape(b_sz, n_ch * chunk, nodes_norm.shape[0], 3)[:, :nt]
    eps_out = jnp.swapaxes(eps_ch, 0, 1).reshape(b_sz, n_ch * chunk, quad_coords_norm.shape[0], 4)[:, :nt]
    return u_out, eps_out


###############################################################################
# Checkpoint utilities
###############################################################################

def parameter_count(params):
    """Count total scalar trainable parameters."""
    return sum(int(x.size) for x in jax.tree_util.tree_leaves(params))


def save_checkpoint(path, params):
    """Save a parameter tree into a pickle-free named .npz archive."""
    flat = {}

    def _collect(prefix, obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                _collect(f"{prefix}.{k}" if prefix else k, v)
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                _collect(f"{prefix}.{i}" if prefix else str(i), v)
        else:
            flat[prefix] = np.asarray(obj)

    _collect("", params)
    np.savez_compressed(path, **flat)


def load_checkpoint(path, template):
    """Load a pickle-free named .npz archive into the parameter tree structure."""
    with np.load(path, allow_pickle=False) as ckpt:
        def _restore(prefix, tmpl):
            if isinstance(tmpl, dict):
                return {k: _restore(f"{prefix}.{k}" if prefix else k, v) for k, v in tmpl.items()}
            if isinstance(tmpl, list):
                return [_restore(f"{prefix}.{i}" if prefix else str(i), v) for i, v in enumerate(tmpl)]
            arr = jnp.asarray(ckpt[prefix], dtype=tmpl.dtype)
            if arr.shape != tmpl.shape:
                raise ValueError(f"Shape mismatch at {prefix}: {arr.shape} vs {tmpl.shape}")
            return arr

        return _restore("", template)
