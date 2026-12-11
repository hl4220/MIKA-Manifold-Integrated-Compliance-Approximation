# Authors: Haolin Li, Chuanjie Cui, Yuyang Miao, Jinshuai Bai, Yuantong Gu, Weiqiu Chen
# Date: 2026-12-10
# Description: Define the 2D hyperelastic annulus MIKA boundary potential super-element and interior field operator.

import math

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

###############################################################################
# Model hyperparameters
###############################################################################

MEAN_RADIUS = 0.925
YOUNGS_MODULUS = 10.0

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

def glorot(key, in_dim, out_dim, scale=1.0, dtype=jnp.float64):
    """Initialize a weight matrix with scaled Glorot uniform sampling."""
    limit = scale * math.sqrt(6.0 / (in_dim + out_dim))
    return jax.random.uniform(key, (in_dim, out_dim), minval=-limit, maxval=limit, dtype=dtype)


def init_res_mlp(key, in_dim, out_dim, width, n_blocks, out_scale=0.05, bias_spread=0.0, dtype=jnp.float64):
    """Initialize a smooth SiLU residual MLP."""
    keys = iter(jax.random.split(key, 2 * n_blocks + 4))
    in_b = (
        jax.random.uniform(next(keys), (width,), minval=-bias_spread, maxval=bias_spread, dtype=dtype)
        if bias_spread > 0.0
        else jnp.zeros((width,), dtype=dtype)
    )
    params = {
        "in_w": glorot(next(keys), in_dim, width, dtype=dtype),
        "in_b": in_b,
        "blocks": [],
    }
    for _ in range(n_blocks):
        bb = (
            jax.random.uniform(next(keys), (width,), minval=-bias_spread, maxval=bias_spread, dtype=dtype)
            if bias_spread > 0.0
            else jnp.zeros((width,), dtype=dtype)
        )
        params["blocks"].append(
            {
                "w": glorot(next(keys), width, width, scale=0.5, dtype=dtype),
                "b": bb,
            }
        )
    params["out_w"] = glorot(next(keys), width, out_dim, scale=out_scale, dtype=dtype)
    params["out_b"] = jnp.zeros((out_dim,), dtype=dtype)
    return params


def apply_smooth_mlp(params, x):
    """Evaluate a smooth SiLU residual MLP."""
    h = jax.nn.silu(x @ params["in_w"] + params["in_b"])
    for blk in params["blocks"]:
        h = h + jax.nn.silu(h @ blk["w"] + blk["b"])
    return h @ params["out_w"] + params["out_b"]


def centered_mlp(params, x):
    """Evaluate a zero-centered residual MLP satisfying f(0) = 0 identically."""
    return apply_smooth_mlp(params, x) - apply_smooth_mlp(params, jnp.zeros_like(x))


def apply_mlp_and_jac_1d(mlp, z):
    """Evaluate a 1D residual MLP and its exact analytical Jacobian in one pass."""
    a0 = z @ mlp["in_w"] + mlp["in_b"]
    s0 = jax.nn.sigmoid(a0)
    h = a0 * s0
    d0 = s0 * (1.0 + a0 * (1.0 - s0))
    blk_ders = []
    for blk in mlp["blocks"]:
        ab = h @ blk["w"] + blk["b"]
        sb = jax.nn.sigmoid(ab)
        h = h + ab * sb
        blk_ders.append((sb * (1.0 + ab * (1.0 - sb)), blk["w"]))
    out = h @ mlp["out_w"] + mlp["out_b"]
    g = mlp["out_w"].T
    for db, wb in reversed(blk_ders):
        g = g + (g * db[None, :]) @ wb.T
    jac = (g * d0[None, :]) @ mlp["in_w"].T
    return out, jac


def ricker_frequencies(rank):
    """Positive Gauss-Hermite frequencies and spectral weights for the 1D Ricker wavelet."""
    nodes, weights = np.polynomial.hermite.hermgauss(2 * rank)
    pos = nodes > 0.0
    nodes, weights = nodes[pos], weights[pos]
    freqs = np.sqrt(2.0) * nodes
    spec_w = 4.0 * weights * (nodes ** 2) / np.sqrt(np.pi)
    spec_w = spec_w / np.sum(spec_w)
    return jnp.asarray(freqs, dtype=jnp.float64), jnp.sqrt(jnp.asarray(spec_w, dtype=jnp.float64))


FIELD_FREQS, FIELD_SQRT_W = ricker_frequencies(FIELD_RANK)


###############################################################################
# 1. Boundary manifold decoder: modal coordinate q -> boundary displacement u_b
###############################################################################

def init_manifold_decoder(seed, modal_dim=MODAL_DIM, aux_dim=AUX_DIM, q_rms=1.0, r_rms=1.0,
                          width=MANIFOLD_WIDTH, n_blocks=MANIFOLD_BLOCKS):
    """Initialize the single-pass O(||q||^2) boundary manifold decoder."""
    mlp = init_res_mlp(
        jax.random.PRNGKey(seed),
        in_dim=modal_dim,
        out_dim=aux_dim,
        width=width,
        n_blocks=n_blocks,
        out_scale=0.05,
        bias_spread=0.6,
        dtype=jnp.float64,
    )
    return {
        "mlp": mlp,
        "q_rms": jnp.asarray(q_rms, dtype=jnp.float64),
        "r_rms": jnp.asarray(r_rms, dtype=jnp.float64),
    }


def predict_r_aux(manifold_params, q_raw):
    """Predict strictly quadratic-onset residual auxiliary boundary modes."""
    z = q_raw / manifold_params["q_rms"]
    z0 = jnp.zeros_like(z)
    mlp = manifold_params["mlp"]
    val0, lin = jax.jvp(lambda w: apply_smooth_mlp(mlp, w), (z0,), (z,))
    return manifold_params["r_rms"] * (apply_smooth_mlp(mlp, z) - val0 - lin)


def decode_boundary_u(manifold_params, q_raw, phi_m, phi_aux):
    """Reconstruct boundary displacements u_b in R^(192, 2) from modal coordinates q."""
    r_aux = predict_r_aux(manifold_params, q_raw)
    return (phi_m @ q_raw + phi_aux @ r_aux).reshape(-1, 2)


###############################################################################
# 2. Pure-coordinate 1D-Ricker MIKA J^T J boundary energy super-element
###############################################################################

def init_potential_network(seed, coord_scale, edge_scale, u_scale, du_scale, d2u_scale, e_scale, lambda_0,
                           c_floor=0.005, heads=POTENTIAL_HEADS, spectral_rank=POTENTIAL_RANK,
                           width=POTENTIAL_WIDTH, blocks=POTENTIAL_BLOCKS, out_ch=POTENTIAL_OUT_CHANNELS):
    """Initialize the pure-coordinate 1D-Ricker MIKA square-root energy density network."""
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(seed), 3)
    init_fracs = np.geomspace(0.06, 0.90, heads)
    init_logits = np.log(init_fracs / (1.0 - init_fracs))
    lam_min = float(np.min(np.asarray(lambda_0, dtype=np.float64)))
    freqs_1d, sqrt_w_1d = ricker_frequencies(spectral_rank)

    return {
        "coord_mlp": init_res_mlp(k1, 12, heads, width, blocks, out_scale=1.0, bias_spread=0.3),
        "value_mlp": init_res_mlp(k2, 18, heads, width, blocks, out_scale=1.0, bias_spread=0.5),
        "readout_mlp": init_res_mlp(k3, 2 * heads, out_ch, width, blocks, out_scale=0.15, bias_spread=0.5),
        "kernel_width_logit": jnp.asarray(init_logits, dtype=jnp.float64),
        "freqs_1d": freqs_1d,
        "sqrt_w_1d": sqrt_w_1d,
        "coord_scale": jnp.asarray(coord_scale, dtype=jnp.float64),
        "edge_scale": jnp.asarray(edge_scale, dtype=jnp.float64),
        "u_scale": jnp.asarray(u_scale, dtype=jnp.float64),
        "du_scale": jnp.asarray(du_scale, dtype=jnp.float64),
        "d2u_scale": jnp.asarray(d2u_scale, dtype=jnp.float64),
        "r_out_scale": jnp.asarray(math.sqrt(2.0 * e_scale), dtype=jnp.float64),
        "floor_stiff": jnp.asarray(c_floor * lam_min * np.ones_like(np.asarray(lambda_0, dtype=np.float64)), dtype=jnp.float64),
    }


def predict_energy_residual(pot_params, u_b, outer_xy, norm_quad_w, sqrt_norm_quad_w):
    """Evaluate pure-coordinate 1D-Ricker MIKA square-root energy density r(u_b) in R^(192, 3)."""
    cs = pot_params["coord_scale"]
    es = pot_params["edge_scale"]
    us = pot_params["u_scale"]
    dus = pot_params["du_scale"]
    d2us = pot_params["d2u_scale"]

    x_def = outer_xy + u_b
    x0_m1, x0_p1 = jnp.roll(outer_xy, 1, axis=0), jnp.roll(outer_xy, -1, axis=0)
    xd_m1, xd_p1 = jnp.roll(x_def, 1, axis=0), jnp.roll(x_def, -1, axis=0)
    u_m1, u_p1 = jnp.roll(u_b, 1, axis=0), jnp.roll(u_b, -1, axis=0)

    x0_sten = jnp.concatenate([outer_xy / cs, (x0_p1 - x0_m1) / (2.0 * es), (x0_p1 - 2.0 * outer_xy + x0_m1) / es], axis=-1)
    xd_sten = jnp.concatenate([x_def / cs, (xd_p1 - xd_m1) / (2.0 * es), (xd_p1 - 2.0 * x_def + xd_m1) / es], axis=-1)
    coord_in = jnp.concatenate([x0_sten, xd_sten], axis=-1)
    kw = 0.12 + (2.20 - 0.12) * jax.nn.sigmoid(pot_params["kernel_width_logit"])

    phi_1d = apply_smooth_mlp(pot_params["coord_mlp"], coord_in)
    phi_mean = jnp.sum(norm_quad_w[:, None] * phi_1d, axis=0)
    phi_var = jnp.sum(norm_quad_w[:, None] * ((phi_1d - phi_mean[None, :]) ** 2), axis=0)
    phi_norm = (phi_1d - phi_mean[None, :]) / (kw * jnp.sqrt(phi_var + 1.0e-6))[None, :]

    freqs_1d = pot_params["freqs_1d"].astype(u_b.dtype)
    sqrt_w_1d = pot_params["sqrt_w_1d"].astype(u_b.dtype)
    phase = phi_norm[:, :, None] * freqs_1d[None, None, :]
    psi_cos = jnp.cos(phase) * sqrt_w_1d[None, None, :]
    psi_sin = jnp.sin(phase) * sqrt_w_1d[None, None, :]

    u_sten = jnp.concatenate([u_b / us, (u_p1 - u_m1) / dus, (u_p1 - 2.0 * u_b + u_m1) / d2us], axis=-1)
    val_in = jnp.concatenate([x0_sten, xd_sten, u_sten], axis=-1)
    val_zero = jnp.concatenate([x0_sten, x0_sten, jnp.zeros_like(u_sten)], axis=-1)
    v_feat = apply_smooth_mlp(pot_params["value_mlp"], val_in) - apply_smooth_mlp(pot_params["value_mlp"], val_zero)
    v_weighted = v_feat * norm_quad_w[:, None]

    c_cos = jnp.einsum("shr,sh->hr", psi_cos, v_weighted)
    c_sin = jnp.einsum("shr,sh->hr", psi_sin, v_weighted)
    spec_agg = jnp.einsum("shr,hr->sh", psi_cos, c_cos) + jnp.einsum("shr,hr->sh", psi_sin, c_sin)
    agg = jnp.concatenate([v_feat, spec_agg], axis=-1)

    z_out = centered_mlp(pot_params["readout_mlp"], agg)
    return pot_params["r_out_scale"] * (sqrt_norm_quad_w[:, None] * z_out)


def eval_super_element(pot_params, manifold_params, q_raw, phi_m, phi_aux, outer_xy, norm_quad_w, sqrt_norm_quad_w):
    """Evaluate strain energy, conservative force, SPD J^T J stiffness, u_b, and J_ub in one jacfwd."""
    def _fwd(q):
        u_b = decode_boundary_u(manifold_params, q, phi_m, phi_aux)
        r_nl = predict_energy_residual(pot_params, u_b, outer_xy, norm_quad_w, sqrt_norm_quad_w)
        return r_nl.reshape(-1), u_b.reshape(-1)

    r_vec, ub_flat = _fwd(q_raw)
    j_r, j_ub = jax.jacfwd(_fwd)(q_raw)

    c_fl = pot_params["floor_stiff"]
    e_el = 0.5 * jnp.sum(r_vec ** 2) + 0.5 * jnp.sum(c_fl * (q_raw ** 2))
    f_q = j_r.T @ r_vec + c_fl * q_raw
    k_gn = j_r.T @ j_r + jnp.diag(c_fl)
    return e_el, f_q, k_gn, ub_flat.reshape(-1, 2), j_ub


###############################################################################
# 3. 64-head R16 1D-Ricker interior displacement field operator
###############################################################################

def init_field_decoder(seed, heads=FIELD_HEADS, width=FIELD_WIDTH, blocks=FIELD_BLOCKS):
    """Initialize the continuous 64-head R16 1D-Ricker interior residual displacement operator."""
    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(seed), 4)
    return {
        "query_coord_mlp": init_res_mlp(k1, 2, heads, width, blocks, out_scale=1.0),
        "source_coord_mlp": init_res_mlp(k2, 2, heads, width, blocks, out_scale=1.0),
        "disp_encoder": init_res_mlp(k3, 2, heads, width, blocks, out_scale=1.0, bias_spread=0.4),
        "readout": init_res_mlp(k4, heads, 2, width, blocks, out_scale=0.05, bias_spread=0.4),
        "kernel_width_logit": jnp.zeros((heads,), dtype=jnp.float64),
    }


def apply_field_residual(field_params, query_coords_norm, outer_coords_norm, boundary_disps_norm):
    """Predict interior nonlinear displacement residual from normalized boundary displacements (B, 192, 2)."""
    q_feat = apply_smooth_mlp(field_params["query_coord_mlp"], query_coords_norm)
    s_feat = apply_smooth_mlp(field_params["source_coord_mlp"], outer_coords_norm)

    q_mean = jnp.mean(q_feat, axis=0)
    s_mean = jnp.mean(s_feat, axis=0)
    pair_ms = jnp.mean((q_feat - q_mean) ** 2, axis=0) + jnp.mean((s_feat - s_mean) ** 2, axis=0) + (q_mean - s_mean) ** 2
    kw = 0.65 + (2.20 - 0.65) * jax.nn.sigmoid(field_params["kernel_width_logit"])
    scale = kw * jnp.sqrt(pair_ms + 1.0e-8)
    center = 0.5 * (q_mean + s_mean)

    q_phase = ((q_feat - center) / scale)[:, :, None] * FIELD_FREQS[None, None, :]
    s_phase = ((s_feat - center) / scale)[:, :, None] * FIELD_FREQS[None, None, :]

    q_cos = jnp.cos(q_phase) * FIELD_SQRT_W
    q_sin = jnp.sin(q_phase) * FIELD_SQRT_W
    s_cos = jnp.cos(s_phase) * FIELD_SQRT_W
    s_sin = jnp.sin(s_phase) * FIELD_SQRT_W

    src_val = centered_mlp(field_params["disp_encoder"], boundary_disps_norm) / float(FIELD_HEADS)
    c_coeff = jnp.einsum("shr,bsh->bhr", s_cos, src_val)
    s_coeff = jnp.einsum("shr,bsh->bhr", s_sin, src_val)
    agg = jnp.einsum("qhr,bhr->bqh", q_cos, c_coeff) + jnp.einsum("qhr,bhr->bqh", q_sin, s_coeff)
    return centered_mlp(field_params["readout"], agg)


def predict_full_field_from_ub(field_params, geom, ub_batch):
    """Reconstruct full 1,344-node displacements (B, 1344, 2) via harmonic lift + MIKA interior residual."""
    coords = geom["coordinates"]
    outer_nodes = jnp.asarray(geom["outer_nodes"], dtype=jnp.int32)
    interior_nodes = jnp.asarray(geom["interior_nodes"], dtype=jnp.int32)
    harm_lift = jnp.asarray(geom["harmonic_lift"], dtype=jnp.float64)
    coord_scale = float(geom["coord_scale"])
    disp_scale = float(geom["disp_scale"])

    norm_int = jnp.asarray(coords[geom["interior_nodes"]] / coord_scale, dtype=jnp.float64)
    norm_out = jnp.asarray(coords[geom["outer_nodes"]] / coord_scale, dtype=jnp.float64)

    bsz = ub_batch.shape[0]
    u_int_lin = (ub_batch.reshape(bsz, -1) @ harm_lift.T).reshape(bsz, -1, 2)
    u_base = jnp.zeros((bsz, len(coords), 2), dtype=ub_batch.dtype)
    u_base = u_base.at[:, outer_nodes, :].set(ub_batch).at[:, interior_nodes, :].set(u_int_lin)
    res = apply_field_residual(field_params, norm_int, norm_out, ub_batch / disp_scale) * disp_scale
    return u_base.at[:, interior_nodes, :].add(res)


###############################################################################
# Checkpoint utilities
###############################################################################

def parameter_count(bundle):
    """Count trainable parameters across the boundary decoder, potential network, and field operator."""
    pot = bundle["potential_params"]
    pot_trainable = {k: pot[k] for k in ("coord_mlp", "value_mlp", "readout_mlp", "kernel_width_logit")}
    trees = (bundle["manifold_params"]["mlp"], pot_trainable, bundle["field_params"])
    return sum(
        int(x.size)
        for t in trees
        for x in jax.tree_util.tree_leaves(t)
        if hasattr(x, "ndim") and x.ndim >= 1
    )


def save_checkpoint(path, bundle):
    """Save the 3-module digital-twin bundle and ring geometry into a pickle-free .npz archive."""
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

    _collect("", bundle)
    np.savez_compressed(path, **flat)


def load_checkpoint(path, template=None):
    """Load a pickle-free named .npz digital-twin archive (with or without a template tree)."""
    with np.load(path, allow_pickle=False) as ckpt:
        if template is not None:
            def _restore(prefix, tmpl):
                if isinstance(tmpl, dict):
                    return {k: _restore(f"{prefix}.{k}" if prefix else k, v) for k, v in tmpl.items()}
                if isinstance(tmpl, list):
                    return [_restore(f"{prefix}.{i}" if prefix else str(i), v) for i, v in enumerate(tmpl)]
                raw = ckpt[prefix]
                target_dtype = np.asarray(tmpl).dtype
                arr = np.asarray(raw, dtype=target_dtype)
                if arr.shape != np.asarray(tmpl).shape:
                    raise ValueError(f"Shape mismatch at {prefix}: {arr.shape} vs {np.asarray(tmpl).shape}")
                return jnp.asarray(arr) if not prefix.startswith("geom.") else arr

            return _restore("", template)

        root = {}
        for key in sorted(ckpt.files):
            parts = key.split(".")
            cur = root
            for p in parts[:-1]:
                cur = cur.setdefault(p, {})
            arr = ckpt[key]
            cur[parts[-1]] = arr if key.startswith("geom.") else jnp.asarray(arr)

        def _dicts_to_lists(node):
            if isinstance(node, dict):
                converted = {k: _dicts_to_lists(v) for k, v in node.items()}
                if converted and all(k.isdigit() for k in converted.keys()):
                    return [converted[str(i)] for i in range(len(converted))]
                return converted
            return node

        return _dicts_to_lists(root)
