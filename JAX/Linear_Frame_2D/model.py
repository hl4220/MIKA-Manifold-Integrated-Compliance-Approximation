# Authors: Haolin Li, Chuanjie Cui, Yuyang Miao, Jinshuai Bai, Yuantong Gu, Weiqiu Chen
# Date: 2026-12-10
# Description: Define the 2D dual-manifold Ricker MIKA compliance operator for the linear square frame.

import jax
import jax.numpy as jnp
import numpy as np

###############################################################################
# Model hyperparameters
###############################################################################

OUTER_SIZE = 1.0
NUMBER_OF_HEADS = 64
MLP_WIDTH = 160
MLP_HIDDEN_LAYERS = 3
SPECTRAL_RANK = 16
MIN_KERNEL_WIDTH = 0.25
MAX_KERNEL_WIDTH = 2.50
INIT_KERNEL_WIDTH = 1.00


###############################################################################
# Coordinate MLP and spectral Ricker basis
###############################################################################

def glorot(key, in_dim, out_dim, scale=1.0):
    """Initialize a weight matrix with Glorot uniform sampling."""
    limit = scale * np.sqrt(6.0 / (in_dim + out_dim))
    return jax.random.uniform(key, (in_dim, out_dim), minval=-limit, maxval=limit, dtype=jnp.float32)


def init_mlp(key, in_dim, width, hidden_layers, out_dim):
    """Initialize a coordinate MLP with residual hidden layers."""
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
    params["output_weight"] = glorot(next(keys), width, out_dim)
    params["output_bias"] = jnp.zeros((out_dim,), dtype=jnp.float32)
    return params


def apply_mlp(params, x):
    """Evaluate the residual coordinate MLP."""
    h = jax.nn.gelu(x @ params["input_weight"] + params["input_bias"])
    for layer in params["hidden"]:
        h = h + jax.nn.gelu(h @ layer["weight"] + layer["bias"])
    return h @ params["output_weight"] + params["output_bias"]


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
# MIKA operator initialization and forward pass
###############################################################################

def init_model(seed=20261113):
    """Initialize dual manifold maps, linear force projection, kernel widths, and readout."""
    q_key, s_key, f_key, o_key = jax.random.split(jax.random.PRNGKey(seed), 4)
    frac = (INIT_KERNEL_WIDTH - MIN_KERNEL_WIDTH) / (MAX_KERNEL_WIDTH - MIN_KERNEL_WIDTH)
    width_logit = float(np.log(frac / (1.0 - frac)))

    return {
        "query_coordinate_map": init_mlp(q_key, 2, MLP_WIDTH, MLP_HIDDEN_LAYERS, NUMBER_OF_HEADS),
        "source_coordinate_map": init_mlp(s_key, 2, MLP_WIDTH, MLP_HIDDEN_LAYERS, NUMBER_OF_HEADS),
        "force_projection": glorot(f_key, 2, NUMBER_OF_HEADS),
        "output_projection": glorot(o_key, NUMBER_OF_HEADS, 2, scale=0.1),
        "kernel_width_logit": jnp.full((NUMBER_OF_HEADS,), width_logit, dtype=jnp.float32),
    }


def forward(params, query_coords, source_coords, source_forces, source_mask):
    """Predict normalized 2D displacements at query_coords (Nq, 2) from boundary forces (B, Ns, 2)."""
    q_norm = 2.0 * query_coords / OUTER_SIZE - 1.0
    s_norm = 2.0 * source_coords / OUTER_SIZE - 1.0

    q_feat = apply_mlp(params["query_coordinate_map"], q_norm)
    s_feat = apply_mlp(params["source_coordinate_map"], s_norm)

    kernel_width = MIN_KERNEL_WIDTH + (MAX_KERNEL_WIDTH - MIN_KERNEL_WIDTH) * jax.nn.sigmoid(
        params["kernel_width_logit"]
    )
    freqs, sqrt_w = ricker_frequencies(SPECTRAL_RANK)

    q_phase = (q_feat[..., None] / kernel_width[None, :, None]) * freqs
    s_phase = (s_feat[..., None] / kernel_width[None, None, :, None]) * freqs

    q_cos = jnp.cos(q_phase) * sqrt_w
    q_sin = jnp.sin(q_phase) * sqrt_w
    s_cos = jnp.cos(s_phase) * sqrt_w
    s_sin = jnp.sin(s_phase) * sqrt_w

    masked_forces = source_forces * source_mask[..., None]
    force_feat = masked_forces @ params["force_projection"]

    cos_coeff = jnp.einsum("bshr,bsh->bhr", s_cos, force_feat)
    sin_coeff = jnp.einsum("bshr,bsh->bhr", s_sin, force_feat)
    latent = jnp.einsum("qhr,bhr->bqh", q_cos, cos_coeff) + jnp.einsum("qhr,bhr->bqh", q_sin, sin_coeff)
    return latent @ params["output_projection"]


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
