# Authors: Haolin Li, Chuanjie Cui, Yuyang Miao, Jinshuai Bai, Yuantong Gu, Weiqiu Chen
# Date: 2026-12-10
# Description: Define the 3D nonlinear half-cylinder MIKA operators (fixed support and single-pass Schur support).

import jax
jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular
import numpy as np

###############################################################################
# Model hyperparameters
###############################################################################

SPECTRAL_RANK = 16

# Fixed-support nonlinear MIKA (497,155 parameters)
FIXED_HEADS = 64
FIXED_WIDTH = 192
FIXED_LAYERS = 3
FIXED_MIN_KW = 0.75
FIXED_MAX_KW = 2.00
FIXED_INIT_KW = 1.25
FIXED_SUM_SCALE = 64.0

# Variable-support single-pass nonlinear Schur-MIKA (N10, 1,569,233 parameters)
SCHUR_MIN_KW = 0.04
SCHUR_MAX_KW = 3.20
G_BLOCKS = 3
C_BLOCK = 6
C_TOT = G_BLOCKS * C_BLOCK
HC = 38
RC = 6
HF = 20
GEOM_DIM = 24
GROUP_INIT_KWC = (0.62, 0.40, 0.20)
GROUP_INIT_KWF = (0.30, 0.19, 0.095)
GROUP_INIT_INVEPS = (45.0, 65.0, 95.0)


###############################################################################
# Shared MLP and spectral Ricker utilities
###############################################################################

def glorot(key, in_dim, out_dim, scale=1.0):
    """Initialize a float32 weight matrix with Glorot uniform sampling."""
    limit = scale * np.sqrt(6.0 / (in_dim + out_dim))
    return jax.random.uniform(key, (in_dim, out_dim), minval=-limit, maxval=limit, dtype=jnp.float32)


def init_logit_in_range(init_val, min_val, max_val):
    """Convert an initial bounded scalar into its unconstrained logit."""
    frac = float(np.clip((init_val - min_val) / (max_val - min_val), 1e-4, 1.0 - 1e-4))
    return float(np.log(frac / (1.0 - frac)))


def init_mlp(key, in_dim, width, hidden_layers, out_dim, out_scale=1.0):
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
        "output_bias": jnp.zeros((out_dim,), dtype=jnp.float32),
    }
    return params


def apply_mlp(params, x):
    """Evaluate a residual GELU MLP."""
    h = jax.nn.gelu(x @ params["input_weight"] + params["input_bias"])
    for layer in params["hidden"]:
        h = h + jax.nn.gelu(h @ layer["weight"] + layer["bias"])
    return h @ params["output_weight"] + params["output_bias"]


def apply_mlp_exact(params, x):
    """Evaluate a residual GELU MLP using the exact erf GELU formula."""
    h = jax.nn.gelu(x @ params["input_weight"] + params["input_bias"], approximate=False)
    for layer in params["hidden"]:
        h = h + jax.nn.gelu(h @ layer["weight"] + layer["bias"], approximate=False)
    return h @ params["output_weight"] + params["output_bias"]


def centered_mlp(params, x):
    """Evaluate MLP(x) - MLP(0) so zero input maps identically to zero."""
    return apply_mlp(params, x) - apply_mlp(params, jnp.zeros_like(x))


def ricker_frequencies(rank=SPECTRAL_RANK):
    """Compute positive Gauss-Hermite frequencies and weights for the signed Ricker wavelet."""
    nodes, weights = np.polynomial.hermite.hermgauss(2 * rank)
    positive = nodes > 0.0
    nodes = nodes[positive]
    weights = weights[positive]
    frequencies = (np.sqrt(2.0) * nodes).astype(np.float32)
    spectral_weights = 4.0 * weights * (nodes ** 2) / np.sqrt(np.pi)
    spectral_weights = (spectral_weights / np.sum(spectral_weights, dtype=np.float64)).astype(np.float32)
    return jnp.asarray(frequencies), jnp.sqrt(jnp.asarray(spectral_weights))


###############################################################################
# Fixed-support 3D nonlinear MIKA operator
###############################################################################

def init_fixed_model(seed=20261119):
    """Initialize the fixed-support 3D nonlinear dual-manifold Ricker MIKA operator."""
    c_key, f_key, r_key = jax.random.split(jax.random.PRNGKey(seed), 3)
    q_map = init_mlp(c_key, 3, FIXED_WIDTH, FIXED_LAYERS, FIXED_HEADS)
    kw_logit = init_logit_in_range(FIXED_INIT_KW, FIXED_MIN_KW, FIXED_MAX_KW)
    return {
        "query_coordinate_map": q_map,
        "source_coordinate_map": jax.tree_util.tree_map(jnp.copy, q_map),
        "force_encoder": init_mlp(f_key, 3, FIXED_WIDTH, FIXED_LAYERS, FIXED_HEADS),
        "readout": init_mlp(r_key, FIXED_HEADS, FIXED_WIDTH, FIXED_LAYERS, 3, out_scale=0.1),
        "kernel_width_logit": jnp.full((FIXED_HEADS,), kw_logit, dtype=jnp.float32),
    }


def forward_fixed(params, query_coords, source_coords, source_forces, source_mask, ref_query_coords, ref_load_coords):
    """Predict normalized 3D finite-deformation displacements under fixed bottom support."""
    q_in = 2.0 * query_coords - 1.0
    s_in = 2.0 * source_coords - 1.0
    rq_in = 2.0 * ref_query_coords - 1.0
    rs_in = 2.0 * ref_load_coords - 1.0

    q_feat = apply_mlp(params["query_coordinate_map"], q_in)
    s_feat = apply_mlp(params["source_coordinate_map"], s_in)

    ref_q = apply_mlp(params["query_coordinate_map"], rq_in)
    ref_s = apply_mlp(params["source_coordinate_map"], rs_in)
    q_mean = jnp.mean(ref_q, axis=0)
    s_mean = jnp.mean(ref_s, axis=0)
    pair_msq = jnp.mean((ref_q - q_mean) ** 2, axis=0) + jnp.mean((ref_s - s_mean) ** 2, axis=0) + (q_mean - s_mean) ** 2

    kw = FIXED_MIN_KW + (FIXED_MAX_KW - FIXED_MIN_KW) * jax.nn.sigmoid(params["kernel_width_logit"])
    scale = kw * jnp.sqrt(pair_msq + 1e-8)
    center = 0.5 * (q_mean + s_mean)
    norm_q = (q_feat - center) / scale
    norm_s = (s_feat - center) / scale

    freqs, sqrt_w = ricker_frequencies(SPECTRAL_RANK)
    q_phase = norm_q[:, :, None] * freqs[None, None, :]
    s_phase = norm_s[:, :, :, None] * freqs[None, None, None, :]

    q_cos = jnp.cos(q_phase) * sqrt_w
    q_sin = jnp.sin(q_phase) * sqrt_w
    s_cos = jnp.cos(s_phase) * sqrt_w
    s_sin = jnp.sin(s_phase) * sqrt_w

    force_feat = centered_mlp(params["force_encoder"], source_forces) * source_mask[:, :, None]
    cos_coeff = jnp.einsum("bshr,bsh->bhr", s_cos, force_feat)
    sin_coeff = jnp.einsum("bshr,bsh->bhr", s_sin, force_feat)
    latent = (
        jnp.einsum("qhr,bhr->bqh", q_cos, cos_coeff) + jnp.einsum("qhr,bhr->bqh", q_sin, sin_coeff)
    ) / jnp.asarray(FIXED_SUM_SCALE, force_feat.dtype)
    return centered_mlp(params["readout"], latent)


###############################################################################
# Variable-support single-pass nonlinear Schur-MIKA operator (N10)
###############################################################################

def _d_gelu_exact(x):
    """Analytical derivative of exact erf-based GELU."""
    inv_sqrt2 = jnp.asarray(0.7071067811865475, dtype=x.dtype)
    inv_sqrt2pi = jnp.asarray(0.3989422804014327, dtype=x.dtype)
    return 0.5 * (1.0 + jax.scipy.special.erf(x * inv_sqrt2)) + x * jnp.exp(-0.5 * x * x) * inv_sqrt2pi


def apply_mlp_with_jac(params, x):
    """Evaluate residual GELU MLP on (Nq, 3) together with its analytical Jacobian (Nq, 3, Out)."""
    u0 = x @ params["input_weight"] + params["input_bias"]
    h = jax.nn.gelu(u0, approximate=False)
    dh = params["input_weight"][None, :, :] * _d_gelu_exact(u0)[:, None, :]
    for layer in params["hidden"]:
        ul = h @ layer["weight"] + layer["bias"]
        h = h + jax.nn.gelu(ul, approximate=False)
        dh = dh + jnp.matmul(dh, layer["weight"]) * _d_gelu_exact(ul)[:, None, :]
    y = h @ params["output_weight"] + params["output_bias"]
    dy = jnp.matmul(dh, params["output_weight"])
    return y, dy


def affine_basis_6d(x_norm):
    """Build 6D Cosserat rigid and linear strain affine basis matrices."""
    z0 = jnp.zeros_like(x_norm[..., 0])
    o1 = jnp.ones_like(x_norm[..., 0])
    x, y, z = x_norm[..., 0], x_norm[..., 1], x_norm[..., 2]
    inv_s2 = jnp.asarray(1.0 / np.sqrt(2.0), dtype=x_norm.dtype)

    rig3 = jnp.stack(
        [
            jnp.stack([o1, z0, z0, z0, z, -y], axis=-1),
            jnp.stack([z0, o1, z0, -z, z0, x], axis=-1),
            jnp.stack([z0, z0, o1, y, -x, z0], axis=-1),
        ],
        axis=-2,
    )
    str3 = jnp.stack(
        [
            jnp.stack([x, z0, z0, y * inv_s2, z0, z * inv_s2], axis=-1),
            jnp.stack([z0, y, z0, x * inv_s2, z * inv_s2, z0], axis=-1),
            jnp.stack([z0, z0, z, z0, y * inv_s2, x * inv_s2], axis=-1),
        ],
        axis=-2,
    )
    rot_part = 0.5 * jnp.stack(
        [
            jnp.stack([z0, z0, z0, o1, z0, z0], axis=-1),
            jnp.stack([z0, z0, z0, z0, o1, z0], axis=-1),
            jnp.stack([z0, z0, z0, z0, z0, o1], axis=-1),
        ],
        axis=-2,
    )
    return jnp.concatenate([rig3, rot_part], axis=-2), jnp.concatenate([str3, jnp.zeros_like(str3)], axis=-2)


def _build_affine_jac_constants():
    z3 = jnp.zeros((3,), dtype=jnp.float32)
    drig = jax.jacrev(lambda q1: affine_basis_6d(q1[None, :])[0][0, :3, :])(z3)
    dstr = jax.jacrev(lambda q1: affine_basis_6d(q1[None, :])[1][0, :3, :])(z3)
    return drig, dstr


_AFF_DRIG_DQ, _AFF_DSTR_DQ = _build_affine_jac_constants()


def build_group_vec_ricker(z_vec, kw_logit, w_ghr, rank):
    """Build grouped 6D Cosserat Vector-Ricker modes."""
    g_cnt, h_cnt, c_cnt = z_vec.shape[-3], z_vec.shape[-2], z_vec.shape[-1]
    kw = SCHUR_MIN_KW + (SCHUR_MAX_KW - SCHUR_MIN_KW) * jax.nn.sigmoid(kw_logit)
    freqs, sqrt_w = ricker_frequencies(rank)
    kw_b = kw.reshape((1,) * (z_vec.ndim - 3) + (g_cnt, h_cnt, 1, 1))
    phase = (z_vec[..., None] / kw_b) * freqs
    phi = jnp.stack([jnp.cos(phase) * sqrt_w, jnp.sin(phase) * sqrt_w], axis=-1)
    phi_m = jnp.moveaxis(phi, -3, -1)
    w_t = jnp.swapaxes(w_ghr, -1, -2)[:, :, :, None, :, :]
    psi_m = jnp.matmul(phi_m[..., None, :], w_t)[..., 0, :]
    psi = jnp.moveaxis(psi_m, -1, -4)
    return psi.reshape(z_vec.shape[:-3] + (g_cnt, c_cnt, h_cnt * 2 * rank))


def build_coarse_with_dphi(z_vec, kw_logit, w_ghr):
    """Build coarse Vector-Ricker modes together with 1D phase derivatives."""
    nq, g_cnt, h_cnt, c_cnt = z_vec.shape
    kw = SCHUR_MIN_KW + (SCHUR_MAX_KW - SCHUR_MIN_KW) * jax.nn.sigmoid(kw_logit)
    freqs, sqrt_w = ricker_frequencies(RC)
    scale_f = (1.0 / kw)[None, :, :, None, None] * freqs[None, None, None, None, :]
    phase = z_vec[..., None] * scale_f
    cos_p = jnp.cos(phase) * sqrt_w
    sin_p = jnp.sin(phase) * sqrt_w

    phi_m = jnp.moveaxis(jnp.stack([cos_p, sin_p], axis=-1), -3, -1)
    w_t = jnp.swapaxes(w_ghr, -1, -2)[:, :, :, None, :, :]
    psi_m = jnp.matmul(phi_m[..., None, :], w_t)[..., 0, :]
    psi = jnp.moveaxis(psi_m, -1, -4).reshape(nq, g_cnt, c_cnt, h_cnt * 2 * RC)

    dphi = jnp.stack([-sin_p * scale_f, cos_p * scale_f], axis=-1)
    dphi_mat = jnp.transpose(dphi, (1, 2, 3, 0, 4, 5)).reshape(g_cnt * h_cnt * c_cnt, nq, 2 * RC)
    return psi, dphi_mat


def init_schur_model(seed=20261130):
    """Initialize the single-pass nonlinear Schur-MIKA operator (N10)."""
    keys = iter(jax.random.split(jax.random.PRNGKey(seed), 32))
    tot_h = HC + HF
    f_frame_d = 3 * C_TOT
    coord_out = G_BLOCKS * tot_h * C_BLOCK + GEOM_DIM + f_frame_d
    c_mlp = init_mlp(next(keys), 3, 368, 4, coord_out)

    base_off = np.linspace(-1.15, 1.15, C_BLOCK, dtype=np.float32)
    off_groups, kwc_list, kwf_list = [], [], []
    for g in range(G_BLOCKS):
        kc, kf = GROUP_INIT_KWC[g], GROUP_INIT_KWF[g]
        off_groups.append(np.concatenate([np.tile(base_off * kc, HC), np.tile(base_off * kf, HF)], axis=0))
        kwc_list.append(jnp.full((HC,), init_logit_in_range(kc, SCHUR_MIN_KW, SCHUR_MAX_KW), dtype=jnp.float32))
        kwf_list.append(jnp.full((HF,), init_logit_in_range(kf, SCHUR_MIN_KW, SCHUR_MAX_KW), dtype=jnp.float32))
    c_mlp["output_bias"] = jnp.asarray(
        np.concatenate(off_groups + [np.zeros((GEOM_DIM + f_frame_d,), dtype=np.float32)], axis=0),
        dtype=jnp.float32,
    )

    g_scale = float(1.0 / np.sqrt(G_BLOCKS))
    wc = (0.24 * g_scale) * jnp.eye(C_BLOCK, dtype=jnp.float32)[None, None, None] + jax.random.uniform(
        next(keys), (G_BLOCKS, HC, RC, C_BLOCK, C_BLOCK), minval=-0.08 * g_scale, maxval=0.08 * g_scale
    )
    wf = (0.040 * g_scale) * jnp.eye(C_BLOCK, dtype=jnp.float32)[None, None, None] + jax.random.uniform(
        next(keys), (G_BLOCKS, HF, SPECTRAL_RANK, C_BLOCK, C_BLOCK), minval=-0.014 * g_scale, maxval=0.014 * g_scale
    )

    w_flin = jnp.tile(0.32 * jnp.eye(3, C_BLOCK, dtype=jnp.float32), (1, G_BLOCKS)) + glorot(next(keys), 3, C_TOT, scale=0.05)
    res_force_mlp = init_mlp(next(keys), 7, 144, 2, 3 * C_TOT, out_scale=0.06)
    readout_mlp = init_mlp(next(keys), 45 + 96, 320, 4, 3 * 45, out_scale=0.04)
    lin_u_init = jnp.tile((1.0 / G_BLOCKS) * jnp.eye(C_BLOCK, 3, dtype=jnp.float32), (G_BLOCKS, 1))

    return {
        "coordinate_map": c_mlp,
        "force_linear": w_flin,
        "res_force_mlp": res_force_mlp,
        "readout_linear": lin_u_init,
        "readout_mlp": readout_mlp,
        "W_coarse": wc,
        "W_fine": wf,
        "kw_logit_coarse": jnp.stack(kwc_list, axis=0),
        "kw_logit_fine": jnp.stack(kwf_list, axis=0),
        "log_lambda_strain": jnp.zeros((G_BLOCKS, 6), dtype=jnp.float32),
        "log_lambda_coarse": jnp.zeros((G_BLOCKS, HC, RC), dtype=jnp.float32),
        "log_rig_scale": jnp.zeros((G_BLOCKS,), dtype=jnp.float32),
        "log_strain_scale": jnp.full((G_BLOCKS,), -0.5, dtype=jnp.float32),
        "log_inv_eps": jnp.asarray([np.log(v) for v in GROUP_INIT_INVEPS], dtype=jnp.float32),
        "log_beta_gl": jnp.asarray(0.0, dtype=jnp.float32),
    }


def _split_coord(raw):
    i_z = G_BLOCKS * (HC + HF) * C_BLOCK
    z = raw[..., :i_z].reshape(raw.shape[:-1] + (G_BLOCKS, HC + HF, C_BLOCK))
    m_geom = jnp.tanh(raw[..., i_z : i_z + GEOM_DIM])
    de_f = raw[..., i_z + GEOM_DIM :].reshape(raw.shape[:-1] + (3, C_TOT)) * 0.15
    return z, m_geom, de_f


def forward_schur(params, query_coords, source_coords, source_forces, source_mask, fixed_coords, fixed_mask, coord_min, coord_span):
    """Predict normalized 3D finite-deformation displacements under variable Dirichlet supports in one Schur pass."""
    q_norm = (2.0 * (query_coords - coord_min) / jnp.maximum(coord_span, 1e-6) - 1.0).astype(jnp.float32)
    xf_norm = (2.0 * (source_coords - coord_min) / jnp.maximum(coord_span, 1e-6) - 1.0).astype(jnp.float32)
    xd_norm = (2.0 * (fixed_coords - coord_min) / jnp.maximum(coord_span, 1e-6) - 1.0).astype(jnp.float32)

    mf = source_mask.astype(jnp.float32)
    md = fixed_mask.astype(jnp.float32)
    f_scaled = (20.0 * source_forces.astype(jnp.float32)) * mf[..., None]

    batch_size, n_src = xf_norm.shape[:2]
    n_fix = xd_norm.shape[1]
    nq = q_norm.shape[0]
    i_z = G_BLOCKS * (HC + HF) * C_BLOCK

    raw_q, d_raw_q = apply_mlp_with_jac(params["coordinate_map"], q_norm)
    z_q_raw, m_geom_q, _ = _split_coord(raw_q)
    dz_q_raw = d_raw_q[:, :, :i_z].reshape(nq, 3, G_BLOCKS, HC + HF, C_BLOCK)

    std_q = jnp.sqrt(jnp.mean((z_q_raw - jnp.mean(z_q_raw, axis=0, keepdims=True)) ** 2, axis=0) + 0.25)
    z_q = z_q_raw / std_q[None]
    dz_q = dz_q_raw / std_q[None, None]

    z_f_raw, _, de_f = _split_coord(apply_mlp_exact(params["coordinate_map"], xf_norm))
    z_d_raw, _, _ = _split_coord(apply_mlp_exact(params["coordinate_map"], xd_norm))
    z_f = z_f_raw / std_q[None, None]
    z_d = z_d_raw / std_q[None, None]

    psi_qf = build_group_vec_ricker(z_q[:, :, HC:], params["kw_logit_fine"], params["W_fine"], SPECTRAL_RANK)
    psi_ff = build_group_vec_ricker(z_f[:, :, :, HC:], params["kw_logit_fine"], params["W_fine"], SPECTRAL_RANK)
    psi_df = (build_group_vec_ricker(z_d[:, :, :, HC:], params["kw_logit_fine"], params["W_fine"], SPECTRAL_RANK) / 4.0) * md[:, :, None, None, None]

    psi_qc, dphi_mat = build_coarse_with_dphi(z_q[:, :, :HC], params["kw_logit_coarse"], params["W_coarse"])
    psi_fc = build_group_vec_ricker(z_f[:, :, :, :HC], params["kw_logit_coarse"], params["W_coarse"], RC)
    psi_dc = build_group_vec_ricker(z_d[:, :, :, :HC], params["kw_logit_coarse"], params["W_coarse"], RC)

    rs = jnp.exp(jnp.clip(params["log_rig_scale"], -2.5, 2.5))
    ss = jnp.exp(jnp.clip(params["log_strain_scale"], -2.5, 2.5))
    rq, sq = affine_basis_6d(q_norm)
    rf, sf = affine_basis_6d(xf_norm)
    rd, sd = affine_basis_6d(xd_norm)

    aff_q = jnp.concatenate([rq[:, None] * rs[None, :, None, None], sq[:, None] * ss[None, :, None, None]], axis=-1)
    aff_f = jnp.concatenate([rf[:, :, None] * rs[None, None, :, None, None], sf[:, :, None] * ss[None, None, :, None, None]], axis=-1)
    aff_d = jnp.concatenate([rd[:, :, None] * rs[None, None, :, None, None], sd[:, :, None] * ss[None, None, :, None, None]], axis=-1)

    big_q = jnp.concatenate([aff_q, psi_qc], axis=-1)
    big_f = jnp.concatenate([aff_f, psi_fc], axis=-1) * mf[:, :, None, None, None]
    big_d = (jnp.concatenate([aff_d, psi_dc], axis=-1) / 4.0) * md[:, :, None, None, None]

    k_tot = big_q.shape[-1]
    big_q_g = jnp.swapaxes(big_q / 4.0, 0, 1).reshape(G_BLOCKS, nq * C_BLOCK, k_tot)
    psi_qf_g = jnp.swapaxes(psi_qf / 4.0, 0, 1).reshape(G_BLOCKS, nq * C_BLOCK, psi_qf.shape[-1])

    big_d_64 = jnp.transpose(big_d, (0, 2, 1, 3, 4)).reshape(batch_size, G_BLOCKS, n_fix * C_BLOCK, k_tot).astype(jnp.float64)
    inv_eps32 = jnp.exp(jnp.clip(params["log_inv_eps"], 0.0, 7.2))
    inv_eps64 = inv_eps32.astype(jnp.float64)
    gram_d = jnp.matmul(jnp.swapaxes(big_d_64, -1, -2), big_d_64)
    gram_d = 0.5 * (gram_d + jnp.swapaxes(gram_d, -1, -2))

    lam_str = (jax.nn.softplus(params["log_lambda_strain"]) + 4e-2).astype(jnp.float64)
    lam_crs = (jax.nn.softplus(params["log_lambda_coarse"]) + 4e-2).astype(jnp.float64)
    lam_crs2 = jnp.broadcast_to(lam_crs[..., None], (G_BLOCKS, HC, RC, 2)).reshape(G_BLOCKS, HC * 2 * RC)
    lam_diag = jnp.concatenate([jnp.full((G_BLOCKS, 6), 1.5e-2, dtype=jnp.float64), lam_str, lam_crs2], axis=-1)

    k_mat = jax.vmap(jnp.diag)(lam_diag)[None] + inv_eps64[None, :, None, None] * gram_d + 1e-6 * jnp.eye(k_tot, dtype=jnp.float64)[None, None]
    chol_l = jnp.linalg.cholesky(k_mat)

    def chol_solve(rhs):
        y = solve_triangular(chol_l, rhs.astype(jnp.float64)[..., None], lower=True)
        return solve_triangular(jnp.swapaxes(chol_l, -1, -2), y, lower=False)[..., 0].astype(jnp.float32)

    f_net = jnp.sum(f_scaled, axis=1) * 0.15
    f_abs = jnp.sum(jnp.sqrt(jnp.sum(f_scaled * f_scaled, axis=-1, keepdims=True) + 1e-12) * mf[..., None], axis=1) * 0.15
    m_net = jnp.sum(jnp.cross(xf_norm, f_scaled), axis=1) * 0.15
    w_load = jnp.concatenate([f_net, f_abs, m_net], axis=-1)
    dw_res = centered_mlp(params["res_force_mlp"], w_load).reshape(batch_size, 3, C_TOT)
    w_eff = params["force_linear"][None, None] + dw_res[:, None] + de_f
    f_ext = (jnp.einsum("bsd,bsdc->bsc", f_scaled, w_eff) * mf[..., None]).reshape(batch_size, n_src, G_BLOCKS, C_BLOCK)

    b_coarse = jnp.einsum("bsgck,bsgc->bgk", big_f / 4.0, f_ext)
    b_fine = jnp.einsum("bsgck,bsgc->bgk", psi_ff / 4.0, f_ext)

    c_0 = chol_solve(b_coarse)
    g_d0 = jnp.einsum("bmgck,bgk->bmgc", big_d, c_0)
    c_fp = b_fine - inv_eps32[None, :, None] * jnp.einsum("bmgck,bmgc->bgk", psi_df, g_d0)
    g_qf = jnp.einsum("bgk,gmk->bgm", c_fp, psi_qf_g).reshape(batch_size, G_BLOCKS, nq, C_BLOCK)
    g_df = jnp.einsum("bmgck,bgk->bmgc", psi_df, c_fp)
    c_1 = chol_solve(inv_eps32[None, :, None] * jnp.einsum("bmgck,bmgc->bgk", big_d, g_df))
    c_eff = c_0 - c_1
    g_qc = jnp.einsum("bgk,gmk->bgm", c_eff, big_q_g).reshape(batch_size, G_BLOCKS, nq, C_BLOCK)
    g_ms = jnp.swapaxes(g_qc + g_qf, 1, 2)

    # Contracted spatial gradient H_c = d(g_coarse_u)/dq_norm
    c_aff = c_eff[:, :, :12]
    c_crs = c_eff[:, :, 12:].reshape(batch_size, G_BLOCKS, HC, RC, 2)
    d_aff_u = jnp.concatenate(
        [_AFF_DRIG_DQ[None] * rs[:, None, None, None], _AFF_DSTR_DQ[None] * ss[:, None, None, None]], axis=-2
    ) / 4.0
    h_aff = jnp.einsum("bgk,gdkq->bgdq", c_aff, d_aff_u)[:, None, :, :, :]
    m_crs = (0.25 * jnp.einsum("bghrs,ghrdc->ghcrsbd", c_crs, params["W_coarse"][:, :, :, :3, :])).reshape(
        G_BLOCKS * HC * C_BLOCK, 2 * RC, batch_size * 3
    )
    dg_dz = jnp.matmul(dphi_mat, m_crs).reshape(G_BLOCKS, HC, C_BLOCK, nq, batch_size, 3)
    h_c = h_aff + jnp.einsum("ghcqbd,qaghc->bqgda", dg_dz, dz_q[:, :, :, :HC])

    # Single-pass nonlinear operator-matrix readout W_u
    g_flat = g_ms.reshape(batch_size, nq, C_TOT)
    v_disp = g_ms[:, :, :, :3]
    theta_rot = g_ms[:, :, :, 3:]
    d01 = g_ms[:, :, 0, :] - g_ms[:, :, 1, :]
    d12 = g_ms[:, :, 1, :] - g_ms[:, :, 2, :]
    gn_s = (jnp.sqrt(jnp.sum(g_ms * g_ms, axis=-1, keepdims=True) + 1e-6) - 1e-3)[..., 0]
    rot_x_disp = jnp.cross(theta_rot, v_disp).reshape(batch_size, nq, 9)

    h_mean = jnp.mean(h_c, axis=2)
    h_diff = (h_c[:, :, 0] - h_c[:, :, 2]).reshape(batch_size, nq, 9)
    v_mean = jnp.mean(v_disp, axis=2)
    h_t_v = jnp.einsum("bqda,bqd->bqa", h_mean, v_mean)
    state_feat = jnp.concatenate([g_flat, d01, d12, gn_s, rot_x_disp, h_t_v], axis=-1)

    beta_gl = jax.nn.softplus(params["log_beta_gl"])
    e_mat = 0.5 * (h_mean + jnp.swapaxes(h_mean, -1, -2) + beta_gl * jnp.matmul(jnp.swapaxes(h_mean, -1, -2), h_mean))
    s2 = np.sqrt(2.0)
    e_voigt = jnp.stack(
        [e_mat[..., 0, 0], e_mat[..., 1, 1], e_mat[..., 2, 2], s2 * e_mat[..., 0, 1], s2 * e_mat[..., 1, 2], s2 * e_mat[..., 0, 2]],
        axis=-1,
    )
    omega_vec = 0.5 * jnp.stack(
        [h_mean[..., 2, 1] - h_mean[..., 1, 2], h_mean[..., 0, 2] - h_mean[..., 2, 0], h_mean[..., 1, 0] - h_mean[..., 0, 1]],
        axis=-1,
    )
    g_glob_mean = jnp.broadcast_to(jnp.mean(g_flat, axis=1, keepdims=True), (batch_size, nq, C_TOT))
    g_glob_rms = jnp.broadcast_to(jnp.sqrt(jnp.mean(g_flat * g_flat, axis=1, keepdims=True) + 1e-6) - 1e-3, (batch_size, nq, C_TOT))
    spat_mom_b = jnp.broadcast_to(jnp.einsum("qa,bqd->bad", q_norm, v_mean).reshape(batch_size, 1, 9) / float(nq), (batch_size, nq, 9))
    m_geom_b = jnp.broadcast_to(m_geom_q[None], (batch_size, nq, GEOM_DIM))

    ctx_feat = jnp.concatenate(
        [h_mean.reshape(batch_size, nq, 9), e_voigt, omega_vec, h_diff, g_glob_mean, g_glob_rms, spat_mom_b, m_geom_b],
        axis=-1,
    )
    u_lin = g_flat @ params["readout_linear"]
    t_op = apply_mlp_exact(params["readout_mlp"], jnp.concatenate([state_feat, ctx_feat], axis=-1)).reshape(batch_size, nq, 3, 45)
    u_nl = jnp.einsum("bqds,bqs->bqd", t_op, state_feat)
    return u_lin + u_nl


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
            key = prefix if prefix in ckpt else prefix.replace(".", "/")
            arr = jnp.asarray(ckpt[key], dtype=tmpl.dtype)
            if arr.shape != tmpl.shape:
                raise ValueError(f"Shape mismatch at {prefix}: {arr.shape} vs {tmpl.shape}")
            return arr

        return _restore("", template)
