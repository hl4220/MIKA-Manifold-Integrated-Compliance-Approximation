# Authors: Haolin Li, Chuanjie Cui, Yuyang Miao, Jinshuai Bai, Yuantong Gu, Weiqiu Chen
# Date: 2026-12-10
# Description: Define the 2D action-conditioned dual-manifold Ricker MIKA damage operator for brittle fracture.

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_default_matmul_precision", "highest")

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

def init_mlp(key, in_dim, out_dim, width=MLP_WIDTH):
    """Initialize a 2-layer residual GELU MLP."""
    keys = jax.random.split(key, 3)
    params = {}
    for name, subkey, s_in, s_out in zip(
        ("input", "hidden", "output"),
        keys,
        (in_dim, width, width),
        (width, width, out_dim),
    ):
        limit = np.sqrt(6.0 / (s_in + s_out))
        params[f"{name}_weight"] = jax.random.uniform(
            subkey, (s_in, s_out), minval=-limit, maxval=limit, dtype=jnp.float32
        )
        params[f"{name}_bias"] = jnp.zeros((s_out,), dtype=jnp.float32)
    return params


def apply_mlp(params, x):
    """Evaluate a 2-layer residual GELU MLP."""
    h = jax.nn.gelu(x @ params["input_weight"] + params["input_bias"])
    h = h + jax.nn.gelu(h @ params["hidden_weight"] + params["hidden_bias"])
    return h @ params["output_weight"] + params["output_bias"]


def ricker_frequencies(rank=SPECTRAL_RANK):
    """Compute positive Gauss-Hermite frequencies and weights for the signed Ricker wavelet."""
    nodes, weights = np.polynomial.hermite.hermgauss(2 * rank)
    positive = nodes > 0.0
    freqs = np.sqrt(2.0) * nodes[positive]
    spec_w = 4.0 / np.sqrt(np.pi) * weights[positive] * (nodes[positive] ** 2)
    amp = np.sqrt(spec_w / spec_w.sum())
    return jnp.asarray(freqs, dtype=jnp.float32), jnp.asarray(amp, dtype=jnp.float32)


###############################################################################
# MIKA fracture operator initialization and forward pass
###############################################################################

def init_model(seed=20261116):
    """Initialize the action-conditioned dual-manifold Ricker damage operator (102,785 parameters)."""
    keys = iter(jax.random.split(jax.random.PRNGKey(seed), 6))
    frac = (INIT_KERNEL_WIDTH - MIN_KERNEL_WIDTH) / (MAX_KERNEL_WIDTH - MIN_KERNEL_WIDTH)
    kw_logit = jnp.full((NUMBER_OF_HEADS,), float(np.log(frac / (1.0 - frac))), dtype=jnp.float32)

    params = {
        "query_map": init_mlp(next(keys), 4, NUMBER_OF_HEADS, MLP_WIDTH),
        "source_map": init_mlp(next(keys), 8, NUMBER_OF_HEADS, MLP_WIDTH),
        "source_encoder": init_mlp(next(keys), 8, NUMBER_OF_HEADS, MLP_WIDTH),
        "readout": init_mlp(next(keys), NUMBER_OF_HEADS + 4, 1, MLP_WIDTH),
        "cross_kernel_logit": kw_logit,
    }
    params["readout"]["output_bias"] = jnp.full((1,), -4.0, dtype=jnp.float32)
    return params


def _query_features(coords_mm, loads_norm):
    """Concatenate normalized [-1, 1]^2 coordinates with biaxial load condition."""
    batch_size = loads_norm.shape[0]
    coords_b = jnp.broadcast_to(coords_mm[None, :, :], (batch_size, coords_mm.shape[0], 2))
    coords_norm = 2.0 * coords_b / LENGTH_MM - 1.0
    cond = jnp.broadcast_to(loads_norm[:, None, :], coords_norm.shape)
    return jnp.concatenate([coords_norm, cond], axis=-1)


def forward(params, loads_mm, query_coords_mm, area_weights, src_coords_mm, src_components, src_weights):
    """Predict continuous phase-field damage d(x, y) in [0, 1] across query_coords_mm (Nq, 2)."""
    batch_size = loads_mm.shape[0]
    loads_norm = loads_mm / jnp.asarray([X_SCALE_MM, Y_SCALE_MM], dtype=jnp.float32)

    src_w = src_weights / jnp.sum(src_weights)
    ref_w = area_weights / jnp.sum(area_weights)

    comp_b = jnp.broadcast_to(src_components[None, :, :], (batch_size, src_coords_mm.shape[0], 2))
    bc_vals = comp_b * loads_norm[:, None, :]
    src_feat = jnp.concatenate([_query_features(src_coords_mm, loads_norm), comp_b, bc_vals], axis=-1)
    ref_feat = _query_features(query_coords_mm, loads_norm)

    src_emb = apply_mlp(params["source_map"], src_feat)
    ref_emb = apply_mlp(params["query_map"], ref_feat)
    src_val = apply_mlp(params["source_encoder"], src_feat)

    q_mean = jnp.sum(ref_emb * ref_w[None, :, None], axis=1)
    q_var = jnp.sum(((ref_emb - q_mean[:, None, :]) ** 2) * ref_w[None, :, None], axis=1)
    s_mean = jnp.sum(src_emb * src_w[None, :, None], axis=1)
    s_var = jnp.sum(((src_emb - s_mean[:, None, :]) ** 2) * src_w[None, :, None], axis=1)

    kw = MIN_KERNEL_WIDTH + (MAX_KERNEL_WIDTH - MIN_KERNEL_WIDTH) * jax.nn.sigmoid(params["cross_kernel_logit"])
    scale = kw[None, :] * jnp.sqrt(q_var + s_var + (q_mean - s_mean) ** 2 + PAIR_RMS_EPS)
    center = 0.5 * (q_mean + s_mean)

    freqs, amp = ricker_frequencies(SPECTRAL_RANK)
    s_phase = (((src_emb - center[:, None, :]) / scale[:, None, :])[..., None]) * freqs
    q_phase = (((ref_emb - center[:, None, :]) / scale[:, None, :])[..., None]) * freqs

    s_cos, s_sin = jnp.cos(s_phase) * amp, jnp.sin(s_phase) * amp
    q_cos, q_sin = jnp.cos(q_phase) * amp, jnp.sin(q_phase) * amp

    weighted_val = src_val * src_w[None, :, None]
    cos_coeff = jnp.einsum("bshr,bsh->bhr", s_cos, weighted_val)
    sin_coeff = jnp.einsum("bshr,bsh->bhr", s_sin, weighted_val)
    latent = jnp.einsum("bqhr,bhr->bqh", q_cos, cos_coeff) + jnp.einsum("bqhr,bhr->bqh", q_sin, sin_coeff)

    logits = apply_mlp(params["readout"], jnp.concatenate([ref_feat, latent], axis=-1))
    return jax.nn.sigmoid(logits[..., 0])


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
