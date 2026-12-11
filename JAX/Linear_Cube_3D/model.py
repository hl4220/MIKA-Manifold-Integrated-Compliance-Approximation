# Authors: Haolin Li, Chuanjie Cui, Yuyang Miao, Jinshuai Bai, Yuantong Gu, Weiqiu Chen
# Date: 2026-12-10
# Description: Define the 3D linear-cube MIKA compliance operators (fixed support and variable Schur support).

import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular
import numpy as np

jax.config.update("jax_default_matmul_precision", "highest")

###############################################################################
# Model hyperparameters
###############################################################################

OUTER_SIZE = 1.0
SPECTRAL_RANK = 16

# Fixed-support 3D MIKA (362,688 parameters)
FIXED_HEADS = 128
FIXED_WIDTH = 224
FIXED_LAYERS = 3
FIXED_MIN_KW = 0.25
FIXED_MAX_KW = 2.50
FIXED_INIT_KW = 1.00

# Variable-support 3D Vector-Ricker Schur-MIKA (362,315 parameters)
SCHUR_MIN_KW = 0.05
SCHUR_MAX_KW = 4.00
SCHUR_INIT_KW_COARSE = 0.50
SCHUR_INIT_KW_FINE = 0.25
COARSE_HEADS = 40
COARSE_RANK = 6
FINE_HEADS = 24
SCHUR_WIDTH = 313


###############################################################################
# Shared MLP and spectral Ricker utilities
###############################################################################

def glorot(key, in_dim, out_dim, scale=1.0):
    """Initialize a weight matrix with Glorot uniform sampling."""
    limit = scale * np.sqrt(6.0 / (in_dim + out_dim))
    return jax.random.uniform(key, (in_dim, out_dim), minval=-limit, maxval=limit, dtype=jnp.float32)


def init_logit_in_range(init_val, min_val, max_val):
    """Convert an initial bounded scalar into its unconstrained logit."""
    frac = float(np.clip((init_val - min_val) / (max_val - min_val), 1e-4, 1.0 - 1e-4))
    return float(np.log(frac / (1.0 - frac)))


def init_mlp(key, in_dim, width, hidden_layers, out_dim, out_scale=1.0):
    """Initialize a 3D coordinate MLP with residual hidden layers."""
    keys = iter(jax.random.split(key, hidden_layers + 2))
    params = {
        "input_weight": glorot(next(keys), in_dim, width),
        "input_bias": jnp.zeros((width,), dtype=jnp.float32),
        "hidden": [],
    }
    for _ in range(hidden_layers):
        params["hidden"].append(
            {
                "weight": glorot(next(keys), width, width),
                "bias": jnp.zeros((width,), dtype=jnp.float32),
            }
        )
    params["output_weight"] = glorot(next(keys), width, out_dim, scale=out_scale)
    params["output_bias"] = jnp.zeros((out_dim,), dtype=jnp.float32)
    return params


def apply_mlp(params, x):
    """Evaluate the residual coordinate MLP."""
    h = jax.nn.gelu(x @ params["input_weight"] + params["input_bias"])
    for layer in params["hidden"]:
        h = h + jax.nn.gelu(h @ layer["weight"] + layer["bias"])
    return h @ params["output_weight"] + params["output_bias"]


def normalize_coordinates(coords):
    """Map physical cube coordinates [0, 1]^3 into [-1, 1]^3."""
    return 2.0 * coords / OUTER_SIZE - 1.0


def ricker_frequencies(rank=SPECTRAL_RANK):
    """Compute positive Gauss-Hermite frequencies and weights for the signed Ricker wavelet."""
    nodes, weights = np.polynomial.hermite.hermgauss(2 * rank)
    positive = nodes > 0.0
    nodes = nodes[positive]
    weights = weights[positive]
    frequencies = np.sqrt(2.0) * nodes
    spectral_weights = 4.0 * weights * (nodes ** 2) / np.sqrt(np.pi)
    spectral_weights = spectral_weights / spectral_weights.sum()
    return (
        jnp.asarray(frequencies, dtype=jnp.float32),
        jnp.sqrt(jnp.asarray(spectral_weights, dtype=jnp.float32)),
    )


###############################################################################
# Fixed-support 3D MIKA operator
###############################################################################

def init_fixed_model(seed=20261115):
    """Initialize the fixed-support 3D dual-manifold Ricker MIKA operator."""
    q_key, s_key, f_key, o_key = jax.random.split(jax.random.PRNGKey(seed), 4)
    width_logit = init_logit_in_range(FIXED_INIT_KW, FIXED_MIN_KW, FIXED_MAX_KW)
    return {
        "query_coordinate_map": init_mlp(q_key, 3, FIXED_WIDTH, FIXED_LAYERS, FIXED_HEADS),
        "source_coordinate_map": init_mlp(s_key, 3, FIXED_WIDTH, FIXED_LAYERS, FIXED_HEADS),
        "force_projection": glorot(f_key, 3, FIXED_HEADS),
        "output_projection": glorot(o_key, FIXED_HEADS, 3, scale=0.1),
        "kernel_width_logit": jnp.full((FIXED_HEADS,), width_logit, dtype=jnp.float32),
    }


def forward_fixed(params, query_coords, source_coords, source_forces, source_mask):
    """Predict normalized 3D displacements under fixed bottom support."""
    q_feat = apply_mlp(params["query_coordinate_map"], normalize_coordinates(query_coords))
    s_feat = apply_mlp(params["source_coordinate_map"], normalize_coordinates(source_coords))

    kw = FIXED_MIN_KW + (FIXED_MAX_KW - FIXED_MIN_KW) * jax.nn.sigmoid(params["kernel_width_logit"])
    freqs, sqrt_w = ricker_frequencies(SPECTRAL_RANK)

    q_phase = (q_feat[..., None] / kw[None, :, None]) * freqs
    s_phase = (s_feat[..., None] / kw[None, None, :, None]) * freqs

    q_cos = jnp.cos(q_phase) * sqrt_w
    q_sin = jnp.sin(q_phase) * sqrt_w
    s_cos = jnp.cos(s_phase) * sqrt_w
    s_sin = jnp.sin(s_phase) * sqrt_w

    force_feat = (source_forces * source_mask[..., None]) @ params["force_projection"]
    cos_coeff = jnp.einsum("bshr,bsh->bhr", s_cos, force_feat)
    sin_coeff = jnp.einsum("bshr,bsh->bhr", s_sin, force_feat)
    latent = jnp.einsum("qhr,bhr->bqh", q_cos, cos_coeff) + jnp.einsum("qhr,bhr->bqh", q_sin, sin_coeff)
    return latent @ params["output_projection"]


###############################################################################
# Variable-support 3D Vector-Ricker Schur-MIKA operator
###############################################################################

def affine_basis_matrices(x_norm):
    """Build 6 SE(3) rigid-body modes and 6 linear symmetric strain modes in 3D."""
    z0 = jnp.zeros_like(x_norm[..., 0])
    o1 = jnp.ones_like(x_norm[..., 0])
    x, y, z = x_norm[..., 0], x_norm[..., 1], x_norm[..., 2]
    inv_s2 = jnp.asarray(1.0 / np.sqrt(2.0), dtype=jnp.float32)

    rig = jnp.stack(
        [
            jnp.stack([o1, z0, z0, z0, z, -y], axis=-1),
            jnp.stack([z0, o1, z0, -z, z0, x], axis=-1),
            jnp.stack([z0, z0, o1, y, -x, z0], axis=-1),
        ],
        axis=-2,
    )
    strain = jnp.stack(
        [
            jnp.stack([x, z0, z0, y * inv_s2, z0, z * inv_s2], axis=-1),
            jnp.stack([z0, y, z0, x * inv_s2, z * inv_s2, z0], axis=-1),
            jnp.stack([z0, z0, z, z0, y * inv_s2, x * inv_s2], axis=-1),
        ],
        axis=-2,
    )
    return rig, strain


def build_vector_ricker_modes(z_vec, kw_logit, weight_hr, rank):
    """Build 3D vector Ricker spectral modes of shape (..., 3, H * 2 * rank)."""
    n_heads = z_vec.shape[-2]
    kw = SCHUR_MIN_KW + (SCHUR_MAX_KW - SCHUR_MIN_KW) * jax.nn.sigmoid(kw_logit)
    freqs, sqrt_w = ricker_frequencies(rank)
    kw_b = kw.reshape((1,) * (z_vec.ndim - 2) + (n_heads, 1, 1))
    phase = (z_vec[..., None] / kw_b) * freqs
    phi = jnp.stack([jnp.cos(phase) * sqrt_w, jnp.sin(phase) * sqrt_w], axis=-1)
    psi = jnp.einsum("...hcrs,hrdc->...dhrs", phi, weight_hr)
    return psi.reshape(z_vec.shape[:-2] + (3, n_heads * 2 * rank))


def init_schur_model(seed=20261128):
    """Initialize the variable-support 3D Vector-Ricker Schur-MIKA operator."""
    keys = iter(jax.random.split(jax.random.PRNGKey(seed), 12))
    kw_c = init_logit_in_range(SCHUR_INIT_KW_COARSE, SCHUR_MIN_KW, SCHUR_MAX_KW)
    kw_f = init_logit_in_range(SCHUR_INIT_KW_FINE, SCHUR_MIN_KW, SCHUR_MAX_KW)
    tot_heads = COARSE_HEADS + FINE_HEADS

    coord_mlp = init_mlp(next(keys), 3, SCHUR_WIDTH, 3, tot_heads * 3)
    off_c = np.tile(np.array([-0.85 * SCHUR_INIT_KW_COARSE, 0.0, 0.85 * SCHUR_INIT_KW_COARSE], dtype=np.float32), COARSE_HEADS)
    off_f = np.tile(np.array([-0.85 * SCHUR_INIT_KW_FINE, 0.0, 0.85 * SCHUR_INIT_KW_FINE], dtype=np.float32), FINE_HEADS)
    coord_mlp["output_bias"] = jnp.asarray(np.concatenate([off_c, off_f], axis=0))

    wc_noise = jax.random.uniform(next(keys), (COARSE_HEADS, COARSE_RANK, 3, 3), minval=-0.16, maxval=0.16, dtype=jnp.float32)
    wf_noise = jax.random.uniform(next(keys), (FINE_HEADS, SPECTRAL_RANK, 3, 3), minval=-0.10, maxval=0.10, dtype=jnp.float32)

    return {
        "coordinate_map": coord_mlp,
        "W_coarse": 0.36 * jnp.eye(3, dtype=jnp.float32)[None, None, :, :] + wc_noise,
        "W_fine": 0.20 * jnp.eye(3, dtype=jnp.float32)[None, None, :, :] + wf_noise,
        "kw_logit_coarse": jnp.full((COARSE_HEADS,), kw_c, dtype=jnp.float32),
        "kw_logit_fine": jnp.full((FINE_HEADS,), kw_f, dtype=jnp.float32),
        "log_lambda_strain": jnp.zeros((6,), dtype=jnp.float32),
        "log_lambda_coarse": jnp.zeros((COARSE_HEADS, COARSE_RANK), dtype=jnp.float32),
        "log_rig_scale": jnp.asarray(0.0, dtype=jnp.float32),
        "log_strain_scale": jnp.asarray(-0.5, dtype=jnp.float32),
        "log_inv_eps": jnp.asarray(float(np.log(55.0)), dtype=jnp.float32),
    }


def forward_schur(params, query_coords, source_coords, source_forces, source_mask, fixed_coords, fixed_mask):
    """Predict normalized 3D displacements under arbitrary Dirichlet support patches via Woodbury Schur elimination."""
    q_norm = normalize_coordinates(query_coords)
    xf_norm = normalize_coordinates(source_coords)
    xd_norm = normalize_coordinates(fixed_coords)

    m_f = source_mask.astype(jnp.float32)
    m_d = fixed_mask.astype(jnp.float32)
    f_masked = source_forces * m_f[..., None]

    batch_size, n_fixed = xd_norm.shape[:2]
    n_query = q_norm.shape[0]
    tot_heads = COARSE_HEADS + FINE_HEADS

    z_q = apply_mlp(params["coordinate_map"], q_norm).reshape(n_query, tot_heads, 3)
    z_f = apply_mlp(params["coordinate_map"], xf_norm).reshape(batch_size, -1, tot_heads, 3)
    z_d = apply_mlp(params["coordinate_map"], xd_norm).reshape(batch_size, n_fixed, tot_heads, 3)

    psi_qf = build_vector_ricker_modes(z_q[:, COARSE_HEADS:, :], params["kw_logit_fine"], params["W_fine"], SPECTRAL_RANK)
    psi_ff = build_vector_ricker_modes(z_f[:, :, COARSE_HEADS:, :], params["kw_logit_fine"], params["W_fine"], SPECTRAL_RANK)
    psi_df = build_vector_ricker_modes(z_d[:, :, COARSE_HEADS:, :], params["kw_logit_fine"], params["W_fine"], SPECTRAL_RANK) * m_d[:, :, None, None]

    psi_qc = build_vector_ricker_modes(z_q[:, :COARSE_HEADS, :], params["kw_logit_coarse"], params["W_coarse"], COARSE_RANK)
    psi_fc = build_vector_ricker_modes(z_f[:, :, :COARSE_HEADS, :], params["kw_logit_coarse"], params["W_coarse"], COARSE_RANK)
    psi_dc = build_vector_ricker_modes(z_d[:, :, :COARSE_HEADS, :], params["kw_logit_coarse"], params["W_coarse"], COARSE_RANK)

    rig_s = jnp.exp(jnp.clip(params["log_rig_scale"], -3.0, 3.0))
    str_s = jnp.exp(jnp.clip(params["log_strain_scale"], -3.0, 3.0))
    rig_q, str_q = affine_basis_matrices(q_norm)
    rig_f, str_f = affine_basis_matrices(xf_norm)
    rig_d, str_d = affine_basis_matrices(xd_norm)

    big_q = jnp.concatenate([rig_q * rig_s, str_q * str_s, psi_qc], axis=-1)
    big_f = jnp.concatenate([rig_f * rig_s, str_f * str_s, psi_fc], axis=-1) * m_f[:, :, None, None]
    big_d = jnp.concatenate([rig_d * rig_s, str_d * str_s, psi_dc], axis=-1) * m_d[:, :, None, None]

    k_tot = big_q.shape[-1]
    inv_eps = jnp.exp(jnp.clip(params["log_inv_eps"], 0.0, 7.5))

    big_d_flat = big_d.reshape(batch_size, n_fixed * 3, k_tot)
    gram_d = jnp.matmul(jnp.swapaxes(big_d_flat, -1, -2), big_d_flat)
    gram_d = 0.5 * (gram_d + jnp.swapaxes(gram_d, -1, -2))

    lam_rig = jnp.full((6,), 1e-4, dtype=jnp.float32)
    lam_strain = jax.nn.softplus(params["log_lambda_strain"]) + 1e-2
    lam_hr = jax.nn.softplus(params["log_lambda_coarse"]) + 1e-2
    lam_elas = jnp.broadcast_to(lam_hr[:, :, None], (COARSE_HEADS, COARSE_RANK, 2)).reshape(COARSE_HEADS * 2 * COARSE_RANK)
    lam_diag = jnp.concatenate([lam_rig, lam_strain, lam_elas], axis=0)

    chol_l = jnp.linalg.cholesky(jnp.diag(lam_diag)[None, :, :] + inv_eps * gram_d)

    def chol_solve(rhs):
        y = solve_triangular(chol_l, rhs[..., None], lower=True)
        return solve_triangular(jnp.swapaxes(chol_l, -1, -2), y, lower=False)[..., 0]

    b_fc = jnp.einsum("bsck,bsc->bk", big_f, f_masked)
    c_0 = chol_solve(b_fc)
    u_d0 = jnp.einsum("bmck,bk->bmc", big_d, c_0)

    c_fine = jnp.einsum("bsck,bsc->bk", psi_ff, f_masked) - inv_eps * jnp.einsum("bmck,bmc->bk", psi_df, u_d0)
    u_q_fine = jnp.matmul(c_fine, psi_qf.reshape(n_query * 3, -1).T).reshape(batch_size, n_query, 3)
    u_d_fine = jnp.einsum("bmck,bk->bmc", psi_df, c_fine)

    c_1 = chol_solve(inv_eps * jnp.einsum("bmck,bmc->bk", big_d, u_d_fine))
    u_q_coarse = jnp.matmul(c_0 - c_1, big_q.reshape(n_query * 3, k_tot).T).reshape(batch_size, n_query, 3)
    return u_q_coarse + u_q_fine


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
