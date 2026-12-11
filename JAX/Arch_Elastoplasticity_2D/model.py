# Authors: Haolin Li, Chuanjie Cui, Yuyang Miao, Jinshuai Bai, Yuantong Gu, Weiqiu Chen
# Date: 2026-12-10
# Description: Define the 2D Omega-arch elastoplasticity MIKA operator with MLS strain extraction and eigenstrain return.

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_default_matmul_precision", "highest")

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
MLS_BANDWIDTH_SCALE = 0.68
PEEQ_NEGATIVE_SLOPE = 0.05
FIXED_SOURCE_SUM_SCALE = 41.0


###############################################################################
# Residual MLP and spectral Ricker quadrature
###############################################################################

def glorot(key, in_dim, out_dim, scale=1.0):
    """Initialize a weight matrix with Glorot uniform sampling."""
    limit = scale * np.sqrt(6.0 / (in_dim + out_dim))
    return jax.random.uniform(key, (in_dim, out_dim), minval=-limit, maxval=limit, dtype=jnp.float32)


def init_mlp(key, in_dim, out_dim, width, out_scale=1.0):
    """Initialize a 2-layer residual GELU MLP."""
    k_in, k_hid, k_out = jax.random.split(key, 3)
    return {
        "input_weight": glorot(k_in, in_dim, width),
        "input_bias": jnp.zeros((width,), dtype=jnp.float32),
        "hidden_weight": glorot(k_hid, width, width),
        "hidden_bias": jnp.zeros((width,), dtype=jnp.float32),
        "output_weight": glorot(k_out, width, out_dim, scale=out_scale),
        "output_bias": jnp.zeros((out_dim,), dtype=jnp.float32),
    }


def apply_mlp(params, x):
    """Evaluate a 2-layer residual GELU MLP."""
    h = jax.nn.gelu(x @ params["input_weight"] + params["input_bias"])
    h = h + jax.nn.gelu(h @ params["hidden_weight"] + params["hidden_bias"])
    return h @ params["output_weight"] + params["output_bias"]


def centered_context_mlp(params, context, delta_trial):
    """Evaluate MLP([context, delta_trial]) - MLP([context, 0]) so zero trial increment gives zero increment."""
    full_in = jnp.concatenate([context, delta_trial], axis=-1)
    zero_in = jnp.concatenate([context, jnp.zeros_like(delta_trial)], axis=-1)
    return apply_mlp(params, full_in) - apply_mlp(params, zero_in)


def ricker_frequencies(rank=SPECTRAL_RANK):
    """Compute positive Gauss-Hermite frequencies and weights for the signed Ricker wavelet."""
    nodes, weights = np.polynomial.hermite.hermgauss(2 * rank)
    positive = nodes > 0.0
    nodes = nodes[positive]
    weights = weights[positive]
    freqs = (np.sqrt(2.0) * nodes).astype(np.float32)
    spec_w = 4.0 * weights * (nodes ** 2) / np.sqrt(np.pi)
    spec_w = (spec_w / np.sum(spec_w, dtype=np.float64)).astype(np.float32)
    return jnp.asarray(freqs), jnp.sqrt(jnp.asarray(spec_w))


###############################################################################
# Mesh-free Moving Least Squares (MLS) local strain operators
###############################################################################

def build_static_mls_operators(coordinates, history_weights, strain_factors):
    """Precompute first-order centered Moving Least Squares (MLS) spatial derivative matrices (N, N)."""
    n_eff = jnp.maximum(jnp.asarray(coordinates.shape[0], dtype=coordinates.dtype), 4.0)
    ell = MLS_BANDWIDTH_SCALE / jnp.sqrt(n_eff)
    dx = (coordinates[None, :, 0] - coordinates[:, None, 0]) / ell
    dy = (coordinates[None, :, 1] - coordinates[:, None, 1]) / ell
    w_ph = history_weights[None, :] * jnp.exp(-0.5 * (dx * dx + dy * dy))

    w_sum = jnp.maximum(jnp.sum(w_ph, axis=-1, keepdims=True), 1e-30)
    hdx = dx - jnp.sum(w_ph * dx, axis=-1, keepdims=True) / w_sum
    hdy = dy - jnp.sum(w_ph * dy, axis=-1, keepdims=True) / w_sum

    ridge = 1e-12 * jnp.squeeze(w_sum, axis=-1) + 1e-30
    s_xx = jnp.sum(w_ph * hdx * hdx, axis=-1) + ridge
    s_xy = jnp.sum(w_ph * hdx * hdy, axis=-1)
    s_yy = jnp.sum(w_ph * hdy * hdy, axis=-1) + ridge
    inv_det = 1.0 / jnp.maximum(s_xx * s_yy - s_xy * s_xy, 1e-30)

    gx = (jnp.asarray(strain_factors[0], dtype=coordinates.dtype) / ell) * (s_yy[:, None] * hdx - s_xy[:, None] * hdy) * w_ph * inv_det[:, None]
    gy = (jnp.asarray(strain_factors[1], dtype=coordinates.dtype) / ell) * (-s_xy[:, None] * hdx + s_xx[:, None] * hdy) * w_ph * inv_det[:, None]
    return gx, gy


def apply_static_mls_strain(gx, gy, u_field):
    """Extract rigid-motion-invariant symmetric strain (B, N, 3) from nodal displacements (B, N, 2)."""
    u_c = u_field - jnp.mean(u_field, axis=-2, keepdims=True)
    exx = jnp.einsum("ph,bh->bp", gx, u_c[..., 0])
    eyy = jnp.einsum("ph,bh->bp", gy, u_c[..., 1])
    exy = 0.5 * (jnp.einsum("ph,bh->bp", gy, u_c[..., 0]) + jnp.einsum("ph,bh->bp", gx, u_c[..., 1]))
    return jnp.stack([exx, eyy, exy], axis=-1)


###############################################################################
# MIKA elastoplasticity operator initialization and closed-loop rollout
###############################################################################

def init_model(seed=20261816):
    """Initialize the dual-manifold trial + MLS return + single-manifold eigenstrain operator (253,692 params)."""
    keys = iter(jax.random.split(jax.random.PRNGKey(seed), 10))
    frac = (INIT_KERNEL_WIDTH - MIN_KERNEL_WIDTH) / (MAX_KERNEL_WIDTH - MIN_KERNEL_WIDTH)
    kw_logit = float(np.log(frac / (1.0 - frac)))

    return {
        "source_map": init_mlp(next(keys), 2, NUMBER_OF_HEADS, MAP_WIDTH),
        "query_map": init_mlp(next(keys), 2, NUMBER_OF_HEADS, MAP_WIDTH),
        "force_weight": glorot(next(keys), 2, NUMBER_OF_HEADS),
        "cross_kernel_logit": jnp.full((NUMBER_OF_HEADS,), kw_logit, dtype=jnp.float32),
        "elastic_u_weight": glorot(next(keys), NUMBER_OF_HEADS, 2, scale=0.5),
        "trial_drive_weight": glorot(next(keys), NUMBER_OF_HEADS, TRIAL_DRIVE_CHANNELS, scale=0.5),
        "return_mlp": init_mlp(next(keys), LOCAL_CONTEXT_CHANNELS + LOCAL_TRIAL_CHANNELS, NUMBER_OF_HEADS, READOUT_WIDTH, out_scale=0.1),
        "self_chart": init_mlp(next(keys), 2, NUMBER_OF_HEADS, MAP_WIDTH),
        "self_kernel_logit": jnp.full((NUMBER_OF_HEADS,), kw_logit, dtype=jnp.float32),
        "plastic_u_weight": glorot(next(keys), NUMBER_OF_HEADS, 2, scale=0.05),
        "feedback_weight": glorot(next(keys), NUMBER_OF_HEADS, TRIAL_DRIVE_CHANNELS, scale=0.1),
        "state_readout": init_mlp(next(keys), LOCAL_CONTEXT_CHANNELS + NUMBER_OF_HEADS + NUMBER_OF_HEADS + 3, 4, STATE_READOUT_WIDTH, out_scale=0.1),
    }


def _flip_x(vec2):
    return vec2 * jnp.asarray([-1.0, 1.0], dtype=vec2.dtype)


def _flip_trial_drive(drive):
    half = TRIAL_DRIVE_CHANNELS // 2
    signs = jnp.concatenate([jnp.ones((half,), dtype=drive.dtype), -jnp.ones((TRIAL_DRIVE_CHANNELS - half,), dtype=drive.dtype)])
    return drive * signs


def _spectral_features(norm_val, freqs, sqrt_w):
    phase = norm_val[..., None] * freqs
    return jnp.cos(phase) * sqrt_w, jnp.sin(phase) * sqrt_w


def precompute_sequence_geometry(params, coordinates, history_weights, source_coords, source_mask):
    """Precompute D1-symmetric dual-manifold trial and fixed-geometry single-manifold features across a path."""
    freqs, sqrt_w = ricker_frequencies(SPECTRAL_RANK)
    norm_w = history_weights / jnp.maximum(jnp.sum(history_weights), 1e-12)

    q_pos = apply_mlp(params["query_map"], coordinates)
    q_mir = apply_mlp(params["query_map"], _flip_x(coordinates))
    c_center = jnp.sum(0.5 * (q_pos + q_mir) * norm_w[:, None], axis=0)
    c_var = jnp.sum(0.5 * ((q_pos - c_center[None, :]) ** 2 + (q_mir - c_center[None, :]) ** 2) * norm_w[:, None], axis=0)
    kw_c = MIN_KERNEL_WIDTH + (MAX_KERNEL_WIDTH - MIN_KERNEL_WIDTH) * jax.nn.sigmoid(params["cross_kernel_logit"])
    c_scale = kw_c * jnp.sqrt(2.0 * c_var + PAIR_RMS_EPS)

    cos_qp, sin_qp = _spectral_features((q_pos - c_center[None, :]) / c_scale[None, :], freqs, sqrt_w)
    cos_qm, sin_qm = _spectral_features((q_mir - c_center[None, :]) / c_scale[None, :], freqs, sqrt_w)

    s_pos = apply_mlp(params["source_map"], source_coords)
    s_mir = apply_mlp(params["source_map"], _flip_x(source_coords))
    cos_sp, sin_sp = _spectral_features((s_pos - c_center[None, None, :]) / c_scale[None, None, :], freqs, sqrt_w)
    cos_sm, sin_sm = _spectral_features((s_mir - c_center[None, None, :]) / c_scale[None, None, :], freqs, sqrt_w)
    s_msk = source_mask.astype(coordinates.dtype)[..., None, None]

    self_h = apply_mlp(params["self_chart"], coordinates)
    s_center = jnp.sum(self_h * norm_w[:, None], axis=0)
    s_var = jnp.sum(((self_h - s_center[None, :]) ** 2) * norm_w[:, None], axis=0)
    kw_s = MIN_KERNEL_WIDTH + (MAX_KERNEL_WIDTH - MIN_KERNEL_WIDTH) * jax.nn.sigmoid(params["self_kernel_logit"])
    s_scale = kw_s * jnp.sqrt(2.0 * s_var + PAIR_RMS_EPS)
    cos_sh, sin_sh = _spectral_features((self_h - s_center[None, :]) / s_scale[None, :], freqs, sqrt_w)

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


@jax.checkpoint
def forward_step(params, geom, gx_h, gy_h, coordinates, history_values, delta_force, free_mask):
    """Advance one incremental elastoplastic load step (history_n, delta_f_n) -> delta_state_n."""
    batch_size = history_values.shape[0]
    coords_b = jnp.broadcast_to(coordinates[None, :, :], (batch_size, coordinates.shape[0], 2))

    u_h = history_values[..., :2]
    z_h = history_values[..., 2:]
    eps_el = apply_static_mls_strain(gx_h, gy_h, u_h) - z_h[..., :3]
    context_h = jnp.concatenate([coords_b, eps_el, z_h], axis=-1)

    # Stage 1: D1-symmetric linear dual-manifold Ricker elastic trial step
    f_pos = delta_force @ params["force_weight"]
    f_mir = _flip_x(delta_force) @ params["force_weight"]

    agg_pos = (
        jnp.einsum("qhr,bhr->bqh", geom["cos_qp"], jnp.einsum("bshr,bsh->bhr", geom["cos_sp"], f_pos))
        + jnp.einsum("qhr,bhr->bqh", geom["sin_qp"], jnp.einsum("bshr,bsh->bhr", geom["sin_sp"], f_pos))
    ) / FIXED_SOURCE_SUM_SCALE
    agg_mir = (
        jnp.einsum("qhr,bhr->bqh", geom["cos_qm"], jnp.einsum("bshr,bsh->bhr", geom["cos_sm"], f_mir))
        + jnp.einsum("qhr,bhr->bqh", geom["sin_qm"], jnp.einsum("bshr,bsh->bhr", geom["sin_sm"], f_mir))
    ) / FIXED_SOURCE_SUM_SCALE

    du_el = 0.5 * (agg_pos @ params["elastic_u_weight"] + _flip_x(agg_mir @ params["elastic_u_weight"]))
    dt_el = 0.5 * (agg_pos @ params["trial_drive_weight"] + _flip_trial_drive(agg_mir @ params["trial_drive_weight"]))
    deps_el = apply_static_mls_strain(gx_h, gy_h, du_el)

    # Stage 2 & 3 (Pass 1): Local return MLP + single-manifold Ricker eigenstrain redistribution
    psi_1 = centered_context_mlp(params["return_mlp"], context_h, jnp.concatenate([deps_el, dt_el], axis=-1))
    w_psi_1 = psi_1 * geom["norm_w"][None, :, None]
    g_1 = (
        jnp.einsum("qkr,bkr->bqk", geom["cos_sh"], jnp.einsum("hkr,bhk->bkr", geom["cos_sh"], w_psi_1))
        + jnp.einsum("qkr,bkr->bqk", geom["sin_sh"], jnp.einsum("hkr,bhk->bkr", geom["sin_sh"], w_psi_1))
    )
    du_pl_1 = g_1 @ params["plastic_u_weight"]

    # Stage 2 & 3 (Pass 2): Equilibrium-coupled return + single-manifold Ricker redistribution
    deps_2 = deps_el + apply_static_mls_strain(gx_h, gy_h, du_pl_1)
    dt_2 = dt_el + g_1 @ params["feedback_weight"]
    psi_2 = centered_context_mlp(params["return_mlp"], context_h, jnp.concatenate([deps_2, dt_2], axis=-1))
    w_psi_2 = psi_2 * geom["norm_w"][None, :, None]
    g_2 = (
        jnp.einsum("qkr,bkr->bqk", geom["cos_sh"], jnp.einsum("hkr,bhk->bkr", geom["cos_sh"], w_psi_2))
        + jnp.einsum("qkr,bkr->bqk", geom["sin_sh"], jnp.einsum("hkr,bhk->bkr", geom["sin_sh"], w_psi_2))
    )
    du_pl_2 = g_2 @ params["plastic_u_weight"]

    du_total = (du_el + du_pl_2) * free_mask[None, :, None]
    raw_state = centered_context_mlp(params["state_readout"], context_h, jnp.concatenate([psi_2, g_2, deps_2], axis=-1))
    raw_dpeeq = raw_state[..., 3:4]
    hard_relu = jax.nn.relu(raw_dpeeq)
    leaky = jnp.where(raw_dpeeq >= 0.0, raw_dpeeq, PEEQ_NEGATIVE_SLOPE * raw_dpeeq)
    dpeeq = jax.lax.stop_gradient(hard_relu - leaky) + leaky
    return jnp.concatenate([du_total, raw_state[..., :3], dpeeq], axis=-1)


def rollout_sequence(params, coordinates, history_weights, gx_h, gy_h, free_mask, update_ratio, init_state, src_coords, src_df, src_mask):
    """Roll out a 20-step closed-loop elastoplastic loading path from initial state init_state (B, N, 6)."""
    geom = precompute_sequence_geometry(params, coordinates, history_weights, src_coords, src_mask)

    def _scan_step(curr_hist, df_t):
        inc = forward_step(params, geom, gx_h, gy_h, coordinates, curr_hist, df_t, free_mask)
        next_hist = curr_hist + inc * update_ratio[None, None, :]
        return next_hist, (inc, next_hist)

    _, (increments, histories) = jax.lax.scan(_scan_step, init_state, jnp.swapaxes(src_df, 0, 1))
    return jnp.swapaxes(increments, 0, 1), jnp.swapaxes(histories, 0, 1)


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
            arr = jnp.asarray(ckpt[prefix], dtype=tmpl.dtype)
            if arr.shape != tmpl.shape:
                raise ValueError(f"Shape mismatch at {prefix}: {arr.shape} vs {tmpl.shape}")
            return arr

        return _restore("", template)
