# Authors: Haolin Li, Chuanjie Cui, Yuyang Miao, Jinshuai Bai, Yuantong Gu, Weiqiu Chen
# Date: 2026-12-10
# Description: Pure-GPU decoupled J^T J Gauss-Newton Cholesky multi-ring contact solver (2-ring buckling and 20-ring cellular packing).

import math
from pathlib import Path
import sys
import time

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import jax.scipy.linalg as jsla
from matplotlib.collections import PolyCollection
import matplotlib.pyplot as plt
import numpy as np

TASK_ROOT = Path(__file__).resolve().parent
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from model import (
    FIELD_FREQS,
    FIELD_SQRT_W,
    MEAN_RADIUS,
    YOUNGS_MODULUS,
    apply_mlp_and_jac_1d,
    apply_smooth_mlp,
    eval_super_element,
    load_checkpoint,
    parameter_count,
)

###############################################################################
# Configuration
###############################################################################

REPO_ROOT = TASK_ROOT.parents[1]
DATA_PATH = REPO_ROOT / "Datasets" / "Hyperelastic_Contact_2D.npz"
PRETRAINED_CKPT = REPO_ROOT / "Checkpoints" / "JAX" / "Hyperelastic_Contact_2D.npz"

# Choose "both", "2ring", or "20ring".
BENCHMARK = "both"

OUTPUT_DIR = TASK_ROOT / "outputs"


###############################################################################
# Smooth C^2 contact primitives and pre-baked MIKA super-element runtime
###############################################################################

def positive_c2(values, eps_val=1.0e-5):
    """Smooth C^2 positive-part function."""
    eps = jnp.asarray(eps_val, dtype=values.dtype)
    return 0.5 * (values + jnp.sqrt(values ** 2 + eps ** 2))


def positive_c2_and_deriv(values, eps_val=1.0e-5):
    """Smooth C^2 positive-part function and its analytical derivative."""
    eps = jnp.asarray(eps_val, dtype=values.dtype)
    rad = jnp.sqrt(values ** 2 + eps ** 2)
    return 0.5 * (values + rad), 0.5 * (1.0 + values / rad)


def smooth_clip_01(values, eps_val=1.0e-3):
    """Smooth C^2 projection onto [0, 1]."""
    return positive_c2(values, eps_val) - positive_c2(values - 1.0, eps_val)


def apply_mlp_from_preact0(mlp, a0):
    """Evaluate a smooth SiLU residual MLP starting from pre-computed first-layer pre-activation."""
    h = jax.nn.silu(a0)
    for blk in mlp["blocks"]:
        h = h + jax.nn.silu(h @ blk["w"] + blk["b"])
    return h @ mlp["out_w"] + mlp["out_b"]


def build_mika_runtime(bundle):
    """Build zero-state pre-baked MIKA super-element runtime preserving all 192 boundary nodes and 65 modes."""
    manifold_params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.float64), bundle["manifold_params"])
    potential_params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.float64), bundle["potential_params"])
    field_params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.float64), bundle["field_params"])
    geom = bundle["geom"]

    m = int(geom["modal_dim"])
    phi_m = jnp.asarray(geom["phi_m"], dtype=jnp.float64)
    phi_aux = jnp.asarray(geom["phi_aux"], dtype=jnp.float64)
    harm_lift = jnp.asarray(geom["harmonic_lift"], dtype=jnp.float64)

    coordinates = np.asarray(geom["coordinates"], dtype=np.float64)
    elements = np.asarray(geom["elements"], dtype=np.int32)
    outer_nodes = np.asarray(geom["outer_nodes"], dtype=np.int32)
    interior_nodes = np.asarray(geom["interior_nodes"], dtype=np.int32)
    outer_weights = np.asarray(geom["outer_weights"], dtype=np.float64)
    coord_scale = float(geom["coord_scale"])
    disp_scale = float(geom["disp_scale"])

    outer_xy_np = coordinates[outer_nodes]
    outer_xy_j = jnp.asarray(outer_xy_np, dtype=jnp.float64)
    outer_w_j = jnp.asarray(outer_weights, dtype=jnp.float64)
    norm_quad_w_j = jnp.asarray(outer_weights / np.sum(outer_weights), dtype=jnp.float64)
    sqrt_norm_quad_w_j = jnp.sqrt(norm_quad_w_j)

    # 1. Pre-bake boundary manifold decoder zero-point value & linear Jacobian
    man_mlp = manifold_params["mlp"]
    inv_q_rms = jnp.broadcast_to(1.0 / manifold_params["q_rms"], (m,))
    man_val0, man_j0 = apply_mlp_and_jac_1d(man_mlp, jnp.zeros((m,), dtype=jnp.float64))
    phi_aux_r = phi_aux * manifold_params["r_rms"]
    phi_eff = phi_m - phi_aux_r @ (man_j0 * inv_q_rms[None, :])
    ub_bias0 = -(phi_aux_r @ man_val0)

    def ring_u_b(q_raw):
        mlp_out = apply_smooth_mlp(man_mlp, q_raw * inv_q_rms)
        return (phi_eff @ q_raw + phi_aux_r @ mlp_out + ub_bias0).reshape(192, 2)

    def fast_decode_ub_and_jac(q_raw):
        mlp_out, mlp_jac = apply_mlp_and_jac_1d(man_mlp, q_raw * inv_q_rms)
        u_loc = (phi_eff @ q_raw + phi_aux_r @ mlp_out + ub_bias0).reshape(192, 2)
        j_ub = phi_eff + phi_aux_r @ (mlp_jac * inv_q_rms[None, :])
        return u_loc, j_ub

    # 2. Pre-bake 1D-Ricker boundary energy zero-deformation reference stencils
    cs = float(potential_params["coord_scale"])
    es = float(potential_params["edge_scale"])
    us = float(potential_params["u_scale"])
    dus = float(potential_params["du_scale"])
    d2us = float(potential_params["d2u_scale"])
    r_out_scale = potential_params["r_out_scale"]
    c_fl = potential_params["floor_stiff"]

    xm1, xp1 = jnp.roll(outer_xy_j, 1, axis=0), jnp.roll(outer_xy_j, -1, axis=0)
    x_sten = jnp.concatenate([outer_xy_j / cs, (xp1 - xm1) / (2.0 * es), (xp1 - 2.0 * outer_xy_j + xm1) / es], axis=-1)
    scale_x6 = jnp.asarray([1.0 / cs, 1.0 / cs, 0.5 / es, 0.5 / es, 1.0 / es, 1.0 / es], dtype=jnp.float64)
    scale_u6 = jnp.asarray([1.0 / us, 1.0 / us, 1.0 / dus, 1.0 / dus, 1.0 / d2us, 1.0 / d2us], dtype=jnp.float64)

    coord_mlp = potential_params["coord_mlp"]
    value_mlp = potential_params["value_mlp"]
    readout_mlp = potential_params["readout_mlp"]

    coord_in0 = jnp.concatenate([x_sten, x_sten], axis=-1)
    coord_a0_base = jnp.asarray(np.asarray(coord_in0 @ coord_mlp["in_w"] + coord_mlp["in_b"]), dtype=jnp.float64)
    coord_u_w = jnp.asarray(np.asarray(scale_x6[:, None] * coord_mlp["in_w"][6:, :]), dtype=jnp.float64)

    val_in0 = jnp.concatenate([x_sten, x_sten, jnp.zeros_like(x_sten)], axis=-1)
    val_a0_base = jnp.asarray(np.asarray(val_in0 @ value_mlp["in_w"] + value_mlp["in_b"]), dtype=jnp.float64)
    val_u_w = jnp.asarray(
        np.asarray(scale_x6[:, None] * value_mlp["in_w"][6:12, :] + scale_u6[:, None] * value_mlp["in_w"][12:, :]),
        dtype=jnp.float64,
    )
    val_zero_out = jnp.asarray(np.asarray(apply_smooth_mlp(value_mlp, val_in0)), dtype=jnp.float64)

    kw_pot = jnp.asarray(np.asarray(0.12 + (2.20 - 0.12) * jax.nn.sigmoid(potential_params["kernel_width_logit"])), dtype=jnp.float64)
    n_heads_pot = int(kw_pot.shape[0])
    freqs_1d_baked = jnp.asarray(np.asarray(potential_params["freqs_1d"]), dtype=jnp.float64)
    sqrt_w_1d_baked = jnp.asarray(np.asarray(potential_params["sqrt_w_1d"]), dtype=jnp.float64)

    readout_zero = apply_smooth_mlp(readout_mlp, jnp.zeros((2 * n_heads_pot,), dtype=jnp.float64))
    readout_mlp_centered = {
        **readout_mlp,
        "out_b": jnp.asarray(np.asarray(readout_mlp["out_b"] - readout_zero), dtype=jnp.float64),
    }

    def fast_mika_r_flat_from_ub(u_b):
        um1, up1 = jnp.roll(u_b, 1, axis=0), jnp.roll(u_b, -1, axis=0)
        u_raw6 = jnp.concatenate([u_b, up1 - um1, up1 - 2.0 * u_b + um1], axis=-1)
        phi_1d = apply_mlp_from_preact0(coord_mlp, coord_a0_base + u_raw6 @ coord_u_w)
        phi_mean = jnp.sum(norm_quad_w_j[:, None] * phi_1d, axis=0)
        phi_var = jnp.sum(norm_quad_w_j[:, None] * ((phi_1d - phi_mean[None, :]) ** 2), axis=0)
        phi_norm = (phi_1d - phi_mean[None, :]) / (kw_pot * jnp.sqrt(phi_var + 1.0e-6))[None, :]
        phase = phi_norm[:, :, None] * freqs_1d_baked[None, None, :]
        psi_cos = jnp.cos(phase) * sqrt_w_1d_baked[None, None, :]
        psi_sin = jnp.sin(phase) * sqrt_w_1d_baked[None, None, :]

        v_feat = apply_mlp_from_preact0(value_mlp, val_a0_base + u_raw6 @ val_u_w) - val_zero_out
        v_weighted = v_feat * norm_quad_w_j[:, None]
        c_cos = jnp.einsum("shr,sh->hr", psi_cos, v_weighted)
        c_sin = jnp.einsum("shr,sh->hr", psi_sin, v_weighted)
        spec_agg = jnp.einsum("shr,hr->sh", psi_cos, c_cos) + jnp.einsum("shr,hr->sh", psi_sin, c_sin)
        z_out = apply_smooth_mlp(readout_mlp_centered, jnp.concatenate([v_feat, spec_agg], axis=-1))
        return (r_out_scale * (sqrt_norm_quad_w_j[:, None] * z_out)).reshape(-1)

    def fast_mika_energy_from_ub(u_b):
        r_vec = fast_mika_r_flat_from_ub(u_b)
        return 0.5 * jnp.sum(r_vec ** 2)

    def ring_energy_only(q_raw):
        return fast_mika_energy_from_ub(ring_u_b(q_raw)) + 0.5 * jnp.sum(c_fl * (q_raw ** 2))

    def ring_fast_force_and_ub(q_raw):
        u_loc, j_ub = fast_decode_ub_and_jac(q_raw)
        e_mika, f_ub = jax.value_and_grad(fast_mika_energy_from_ub)(u_loc)
        return e_mika + 0.5 * jnp.sum(c_fl * (q_raw ** 2)), j_ub.T @ f_ub.reshape(384) + c_fl * q_raw, u_loc, j_ub

    def ring_k_gn_only(q_raw):
        u_loc, j_ub = fast_decode_ub_and_jac(q_raw)
        tangents = jnp.moveaxis(j_ub.reshape(192, 2, m), -1, 0)
        _, lin_r = jax.linearize(fast_mika_r_flat_from_ub, u_loc)
        j_r = jax.vmap(lin_r)(tangents).T
        return j_r.T @ j_r + jnp.diag(c_fl)

    # 3. Pre-bake Stage-3 interior field MIKA spectral bases (post-convergence readout only)
    outer_nodes_j = jnp.asarray(outer_nodes)
    interior_nodes_j = jnp.asarray(interior_nodes)
    norm_int_j = jnp.asarray(coordinates[interior_nodes] / coord_scale, dtype=jnp.float64)
    norm_out_j = jnp.asarray(outer_xy_np / coord_scale, dtype=jnp.float64)

    qf0 = apply_smooth_mlp(field_params["query_coord_mlp"], norm_int_j)
    sf0 = apply_smooth_mlp(field_params["source_coord_mlp"], norm_out_j)
    qm0, sm0 = jnp.mean(qf0, axis=0), jnp.mean(sf0, axis=0)
    pms0 = jnp.mean((qf0 - qm0) ** 2, axis=0) + jnp.mean((sf0 - sm0) ** 2, axis=0) + (qm0 - sm0) ** 2
    kw_f = 0.65 + (2.20 - 0.65) * jax.nn.sigmoid(field_params["kernel_width_logit"])
    sc_f = kw_f * jnp.sqrt(pms0 + 1.0e-8)
    ctr_f = 0.5 * (qm0 + sm0)
    q_ph0 = ((qf0 - ctr_f) / sc_f)[:, :, None] * FIELD_FREQS[None, None, :]
    s_ph0 = ((sf0 - ctr_f) / sc_f)[:, :, None] * FIELD_FREQS[None, None, :]
    q_cos_b = jnp.asarray(np.asarray(jnp.cos(q_ph0) * FIELD_SQRT_W), dtype=jnp.float64)
    q_sin_b = jnp.asarray(np.asarray(jnp.sin(q_ph0) * FIELD_SQRT_W), dtype=jnp.float64)
    s_cos_b = jnp.asarray(np.asarray(jnp.cos(s_ph0) * FIELD_SQRT_W), dtype=jnp.float64)
    s_sin_b = jnp.asarray(np.asarray(jnp.sin(s_ph0) * FIELD_SQRT_W), dtype=jnp.float64)

    d_enc = field_params["disp_encoder"]
    d_enc_c = {**d_enc, "out_b": jnp.asarray(np.asarray(d_enc["out_b"] - apply_smooth_mlp(d_enc, jnp.zeros((2,), dtype=jnp.float64))), dtype=jnp.float64)}
    f_rd = field_params["readout"]
    f_rd_c = {**f_rd, "out_b": jnp.asarray(np.asarray(f_rd["out_b"] - apply_smooth_mlp(f_rd, jnp.zeros((q_cos_b.shape[1],), dtype=jnp.float64))), dtype=jnp.float64)}

    @jax.jit
    def reconstruct_full_fields(q_raw_batch):
        ub_batch = jax.vmap(ring_u_b)(q_raw_batch)
        bsz = ub_batch.shape[0]
        u_int_lin = (ub_batch.reshape(bsz, -1) @ harm_lift.T).reshape(bsz, -1, 2)
        u_base = jnp.zeros((bsz, len(coordinates), 2), dtype=ub_batch.dtype)
        u_base = u_base.at[:, outer_nodes_j, :].set(ub_batch).at[:, interior_nodes_j, :].set(u_int_lin)

        src_val = apply_smooth_mlp(d_enc_c, ub_batch / disp_scale) / 64.0
        c_coeff = jnp.einsum("shr,bsh->bhr", s_cos_b, src_val)
        s_coeff = jnp.einsum("shr,bsh->bhr", s_sin_b, src_val)
        agg = jnp.einsum("qhr,bhr->bqh", q_cos_b, c_coeff) + jnp.einsum("qhr,bhr->bqh", q_sin_b, s_coeff)
        return u_base.at[:, interior_nodes_j, :].add(apply_smooth_mlp(f_rd_c, agg) * disp_scale)

    # Verify exact algebraic identity (< 1e-10) between pre-baked runtime and full super-element
    q_chk = 0.04 * jax.random.normal(jax.random.PRNGKey(99), (m,), dtype=jnp.float64)
    e_ref, fq_ref, k_ref, ub_ref, _ = eval_super_element(
        potential_params, manifold_params, q_chk, phi_m, phi_aux, outer_xy_j, norm_quad_w_j, sqrt_norm_quad_w_j
    )
    e_b, fq_b, ub_b, _ = ring_fast_force_and_ub(q_chk)
    k_b = ring_k_gn_only(q_chk)
    assert float(jnp.max(jnp.abs(ub_b - ub_ref))) < 1.0e-12
    assert float(jnp.abs(e_b - e_ref)) < 1.0e-11
    assert float(jnp.max(jnp.abs(fq_b - fq_ref))) < 1.0e-10
    assert float(jnp.max(jnp.abs(k_b - k_ref))) < 1.0e-10

    return {
        "m": m,
        "coordinates": coordinates,
        "elements": elements,
        "outer_nodes": outer_nodes,
        "outer_weights": outer_weights,
        "outer_xy_j": outer_xy_j,
        "outer_w_j": outer_w_j,
        "ring_u_b": ring_u_b,
        "ring_energy_only": ring_energy_only,
        "ring_k_gn_only": ring_k_gn_only,
        "ring_fast_force_and_ub": ring_fast_force_and_ub,
        "reconstruct_full_fields": reconstruct_full_fields,
    }


###############################################################################
# Benchmark 1: Sub-second 2-ring 18-deg sloped-channel buckling solver
###############################################################################

def create_two_ring_sloped_geometry(coordinates, outer_nodes, slope_deg=18.0, right_gap=0.18):
    """Construct the initial 2-ring configuration on an 18-degree inclined channel."""
    outer_xy = coordinates[outer_nodes]
    r_flat = float(-np.min(outer_xy[:, 1]))
    alpha = math.radians(slope_deg)
    ca, sa = math.cos(alpha), math.sin(alpha)
    rot_tilt = np.asarray([[ca, -sa], [sa, ca]], dtype=np.float64)
    t_slope = np.asarray([ca, sa], dtype=np.float64)
    n_slope = np.asarray([-sa, ca], dtype=np.float64)

    xo_tilt = outer_xy @ rot_tilt.T
    min_x_rel = float(np.min(xo_tilt[:, 0]))
    n_off = r_flat + 2.0e-4
    s_l = (-min_x_rel + 0.005 + n_off * sa) / ca
    c_l = s_l * t_slope + n_off * n_slope
    c_r = (s_l + 2.0 * r_flat + 0.008) * t_slope + n_off * n_slope

    return {
        "slope_deg": slope_deg,
        "slope_rad": alpha,
        "centres": np.stack([c_l, c_r], axis=0),
        "angles": np.asarray([alpha, alpha], dtype=np.float64),
        "box_width": float(np.max(c_r[0] + xo_tilt[:, 0])) + right_gap,
        "initial_top": float(np.max(c_r[1] + xo_tilt[:, 1])) + 0.010,
        "init_meshes": np.stack([c_l + coordinates @ rot_tilt.T, c_r + coordinates @ rot_tilt.T], axis=0),
    }


def solve_two_ring_sloped_buckling(rt, closures=np.linspace(0.04, 1.20, 30)):
    """Run the pure-GPU adaptive J^T J Powell-Dogleg Cholesky solver across 30 compression stations."""
    m = rt["m"]
    dpc = m + 3
    total_dofs = 2 * dpc
    r0_scale = MEAN_RADIUS

    outer_xy_np = rt["coordinates"][rt["outer_nodes"]]
    mean_edge = float(np.mean(np.linalg.norm(np.roll(outer_xy_np, -1, axis=0) - outer_xy_np, axis=1)))
    geom = create_two_ring_sloped_geometry(rt["coordinates"], rt["outer_nodes"], slope_deg=18.0, right_gap=0.18)

    centres_j = jnp.asarray(geom["centres"], dtype=jnp.float64)
    angles_j = jnp.asarray(geom["angles"], dtype=jnp.float64)
    box_width = geom["box_width"]
    initial_top = geom["initial_top"]
    outer_xy_j = rt["outer_xy_j"]
    outer_w_j = rt["outer_w_j"]

    pair_stride = 3
    penalty = 3.0 * YOUNGS_MODULUS / mean_edge
    soft_dist_sq = (0.35 * mean_edge) ** 2
    sub_idx = jnp.arange(0, 192, pair_stride, dtype=jnp.int32)
    sqrt_half_pen_w_sub = jnp.sqrt(0.5 * penalty * float(pair_stride) * outer_w_j[sub_idx])
    eps_wall, eps_pair = 5.0e-4, 5.0e-4
    sin_a, cos_a = math.sin(geom["slope_rad"]), math.cos(geom["slope_rad"])
    m_slope = jnp.asarray([sin_a, -cos_a], dtype=jnp.float64)
    m_slope_outer = m_slope[:, None] * m_slope[None, :]

    def one_point_rho(pt_xy, master_xy, w_sqrt_pt):
        edges = jnp.roll(master_xy, -1, axis=0) - master_xy
        rel = pt_xy[None, :] - master_xy
        frac = smooth_clip_01(jnp.sum(rel * edges, axis=1) / jnp.maximum(jnp.sum(edges ** 2, axis=1), 1.0e-20), 1.0e-3)
        closest = master_xy + frac[:, None] * edges
        diff = pt_xy[None, :] - closest
        dist_sq = jnp.sum(diff ** 2, axis=1)
        normals = jnp.stack([edges[:, 1], -edges[:, 0]], axis=1)
        normals = normals / jnp.maximum(jnp.linalg.norm(normals, axis=1)[:, None], 1.0e-20)
        assoc_w = jax.nn.softmax(-(dist_sq - jax.lax.stop_gradient(jnp.min(dist_sq))) / soft_dist_sq)
        return w_sqrt_pt * positive_c2(-jnp.sum(assoc_w * jnp.sum(diff * normals, axis=1)), eps_pair)

    one_way_rho = jax.vmap(one_point_rho, in_axes=(0, None, 0))
    vg_one_way = jax.vmap(jax.value_and_grad(one_point_rho, argnums=(0, 1)), in_axes=(0, None, 0))
    eval_k_gn_two = lambda q_two: jax.vmap(rt["ring_k_gn_only"])(q_two)

    def wall_energy(xg, top_y):
        pl = positive_c2(-xg[:, 0], eps_wall)
        pr = positive_c2(xg[:, 0] - box_width, eps_wall)
        ps = positive_c2(xg[:, 0] * sin_a - xg[:, 1] * cos_a, eps_wall)
        pt = positive_c2(xg[:, 1] - top_y, eps_wall)
        return 0.5 * penalty * jnp.sum(outer_w_j * (pl ** 2 + pr ** 2 + ps ** 2 + pt ** 2))

    def top_reaction(xg, top_y):
        pt, dpt = positive_c2_and_deriv(xg[:, 1] - top_y, eps_wall)
        return jnp.sum(penalty * outer_w_j * pt * dpt)

    def ring_outer(z_i, c0, a0):
        ang = a0 + z_i[m + 2] / r0_scale
        ca, sa = jnp.cos(ang), jnp.sin(ang)
        rot = jnp.asarray([[ca, -sa], [sa, ca]])
        return c0 + z_i[m : m + 2] + (outer_xy_j + rt["ring_u_b"](z_i[:m])) @ rot.T

    def total_energy(state, top_y):
        zr = state.reshape(2, dpc)
        x0 = ring_outer(zr[0], centres_j[0], angles_j[0])
        x1 = ring_outer(zr[1], centres_j[1], angles_j[1])
        e_el = rt["ring_energy_only"](zr[0, :m]) + rt["ring_energy_only"](zr[1, :m])
        r12 = one_way_rho(x0[sub_idx], x1[sub_idx], sqrt_half_pen_w_sub)
        r21 = one_way_rho(x1[sub_idx], x0[sub_idx], sqrt_half_pen_w_sub)
        return e_el + wall_energy(x0, top_y) + wall_energy(x1, top_y) + 0.5 * (jnp.sum(r12 ** 2) + jnp.sum(r21 ** 2))

    def per_ring_sloped(z_i, k_gn_q, c0, a0, top_y):
        e_el, f_q, u_loc, j_ub = rt["ring_fast_force_and_ub"](z_i[:m])
        ang = a0 + z_i[m + 2] / r0_scale
        ca, sa = jnp.cos(ang), jnp.sin(ang)
        rot = jnp.asarray([[ca, -sa], [sa, ca]])
        y_loc = outer_xy_j + u_loc
        xg = c0 + z_i[m : m + 2] + y_loc @ rot.T

        b_q = jnp.einsum("ab,nbk->nak", rot, j_ub.reshape(192, 2, m))
        b_tx = jnp.broadcast_to(jnp.asarray([1.0, 0.0])[None, :, None], (192, 2, 1))
        b_ty = jnp.broadcast_to(jnp.asarray([0.0, 1.0])[None, :, None], (192, 2, 1))
        d_sth = jnp.stack([-sa * y_loc[:, 0] - ca * y_loc[:, 1], ca * y_loc[:, 0] - sa * y_loc[:, 1]], axis=1)[:, :, None] / r0_scale
        b_3 = jnp.concatenate([b_q, b_tx, b_ty, d_sth], axis=2)

        pl, dpl = positive_c2_and_deriv(-xg[:, 0], eps_wall)
        pr, dpr = positive_c2_and_deriv(xg[:, 0] - box_width, eps_wall)
        ps, dps = positive_c2_and_deriv(xg[:, 0] * sin_a - xg[:, 1] * cos_a, eps_wall)
        pt, dpt = positive_c2_and_deriv(xg[:, 1] - top_y, eps_wall)

        ew = 0.5 * penalty * jnp.sum(outer_w_j * (pl ** 2 + pr ** 2 + ps ** 2 + pt ** 2))
        fx = penalty * outer_w_j * (-pl * dpl + pr * dpr + ps * dps * sin_a)
        fy = penalty * outer_w_j * (-ps * dps * cos_a + pt * dpt)
        f_nodal = jnp.stack([fx, fy], axis=1).reshape(384)

        k_2x2 = jnp.zeros((192, 2, 2), dtype=z_i.dtype)
        k_2x2 = k_2x2.at[:, 0, 0].add(penalty * outer_w_j * (dpl ** 2 + dpr ** 2)).at[:, 1, 1].add(penalty * outer_w_j * (dpt ** 2))
        k_2x2 = k_2x2 + (penalty * outer_w_j * (dps ** 2))[:, None, None] * m_slope_outer[None, :, :]

        g_i = jnp.concatenate([f_q, jnp.zeros((3,))]) + b_3.reshape(384, dpc).T @ f_nodal
        k_i = jnp.zeros((dpc, dpc)).at[:m, :m].set(k_gn_q) + jnp.einsum("nai,nab,nbj->ij", b_3, k_2x2, b_3)
        return e_el + ew, g_i, k_i, xg, b_3[sub_idx]

    def assemble_two_ring(state, k_cache, top_y):
        zr = state.reshape(2, dpc)
        e_r, g_r, k_r, x_globs, b_subs = jax.vmap(per_ring_sloped, in_axes=(0, 0, 0, 0, None))(zr, k_cache, centres_j, angles_j, top_y)
        o1, o2, b1, b2 = x_globs[0, sub_idx], x_globs[1, sub_idx], b_subs[0], b_subs[1]
        rho_12, (gpt_12, gma_12) = vg_one_way(o1, o2, sqrt_half_pen_w_sub)
        rho_21, (gpt_21, gma_21) = vg_one_way(o2, o1, sqrt_half_pen_w_sub)
        jp = jnp.concatenate(
            [
                jnp.concatenate([jnp.einsum("sa,sak->sk", gpt_12, b1), jnp.einsum("sma,mak->sk", gma_12, b2)], axis=1),
                jnp.concatenate([jnp.einsum("sma,mak->sk", gma_21, b1), jnp.einsum("sa,sak->sk", gpt_21, b2)], axis=1),
            ],
            axis=0,
        )
        rho = jnp.concatenate([rho_12, rho_21], axis=0)
        h_gn = jnp.zeros((total_dofs, total_dofs)).at[:dpc, :dpc].set(k_r[0]).at[dpc:, dpc:].set(k_r[1]) + jp.T @ jp
        return jnp.sum(e_r) + 0.5 * jnp.sum(rho ** 2), g_r.reshape(-1) + jp.T @ rho, h_gn, x_globs

    pose_mask = jnp.zeros((2, dpc)).at[:, m:].set(1.0).reshape(-1)
    prox_gamma = 5.0e-6

    def solve_one_substep(state_prev, dz_vel, dc_step, top_y, k_in, q_ref_in, mu_in, max_it=22):
        dz_sec = (dc_step * dz_vel) / jnp.maximum(1.0, jnp.max(jnp.abs(dc_step * dz_vel)) / 0.065)
        dz_aff = jnp.zeros((2, dpc)).at[1, m + 1].set(-0.5 * dc_step).reshape(-1)
        cands0 = jnp.stack([state_prev, state_prev + 0.6 * dz_aff, state_prev + 0.90 * dz_sec], axis=0)
        state_ref = cands0[jnp.argmin(jax.vmap(lambda sc: total_energy(sc, top_y))(cands0))]
        obj_fn = lambda st: total_energy(st, top_y) + 0.5 * prox_gamma * jnp.sum(((st - state_ref) * pose_mask) ** 2)

        def cond_f(carry):
            _, _, _, _, it, conv, stalled = carry
            return (it < max_it) & (~conv) & (~stalled)

        def body_f(carry):
            st, k_c, q_rk, mu_c, it, _, _ = carry
            q_two = st.reshape(2, dpc)[:, :m]
            need_k = jnp.max(jnp.abs(q_two - q_rk)) > 1.2e-2
            k_n = jax.lax.cond(need_k, eval_k_gn_two, lambda _: k_c, q_two)
            qr_n = jnp.where(need_k, q_two, q_rk)

            e_ph, g_ph, h_gn, _ = assemble_two_ring(st, k_n, top_y)
            dzp = (st - state_ref) * pose_mask
            e0 = e_ph + 0.5 * prox_gamma * jnp.sum(dzp ** 2)
            g = g_ph + prox_gamma * dzp
            h_tot = 0.5 * (h_gn + h_gn.T) + jnp.diag(prox_gamma * pose_mask)
            d_diag = jnp.maximum(jnp.diag(h_tot), 1.0e-6)
            eq_g = jnp.max(jnp.abs(g.reshape(2, dpc)[:, :m]) / jnp.sqrt(d_diag.reshape(2, dpc)[:, :m]))
            pose_g = jnp.max(jnp.abs(g.reshape(2, dpc)[:, m:]))
            conv_now = (eq_g <= 3.5e-4) & (pose_g <= 4.0e-4)

            def _lm(_):
                reg_d = jnp.maximum(mu_c * d_diag, 1.0e-8)
                dz_raw = jsla.cho_solve(jsla.cho_factor(h_tot + jnp.diag(reg_d), lower=True), -g)
                dz_lm = dz_raw / jnp.maximum(1.0, jnp.max(jnp.abs(dz_raw)) / 0.095)
                slp = jnp.dot(g, dz_lm)
                ulp = 1.0e-14 * jnp.maximum(jnp.abs(e0), 1.0e-6)
                st_fast = st + dz_lm
                e_fast = obj_fn(st_fast)
                ok_fast = jnp.isfinite(e_fast) & (slp < 0.0) & (e_fast <= e0 + 1.0e-4 * slp + ulp)

                def _acc(_):
                    pred_red = jnp.maximum(-(slp + 0.5 * jnp.dot(dz_lm, h_tot @ dz_lm + reg_d * dz_lm)), 1.0e-30)
                    rho = (e0 - e_fast) / pred_red
                    mu_nx = jnp.where(rho > 0.70, jnp.maximum(1.0e-7, 0.30 * mu_c), jnp.where(rho < 0.25, jnp.minimum(25.0, 3.0 * mu_c), mu_c))
                    return st_fast, k_n, qr_n, mu_nx, it + 1, jnp.asarray(False), jnp.asarray(False)

                def _fb(_):
                    p_sd = -g / d_diag
                    tau = jnp.sum(-g * p_sd) / jnp.maximum(jnp.sum(p_sd * (h_tot @ p_sd)), 1.0e-30)
                    dz_cp = (tau * p_sd) / jnp.maximum(1.0, jnp.max(jnp.abs(tau * p_sd)) / 0.095)
                    fb_dirs = jnp.stack([0.35 * dz_lm, 0.5 * (dz_cp + dz_lm), dz_cp, 0.25 * dz_cp], axis=0)
                    fb_trs = st[None, :] + fb_dirs
                    fb_es = jax.vmap(obj_fn)(fb_trs)
                    fb_slps = jnp.einsum("d,kd->k", g, fb_dirs)
                    fb_v = jnp.isfinite(fb_es) & (fb_slps < 0.0) & (fb_es <= e0 + 1.0e-4 * fb_slps + ulp)
                    ok_fb = jnp.any(fb_v)
                    st_nx = jnp.where(ok_fb, fb_trs[jnp.argmin(jnp.where(fb_v, fb_es, jnp.inf))], st)
                    mu_nx = jnp.where(ok_fb, jnp.minimum(25.0, jnp.maximum(6.0 * mu_c, 1.0e-4)), jnp.minimum(50.0, jnp.maximum(20.0 * mu_c, 1.0e-2)))
                    return st_nx, k_n, qr_n, mu_nx, it + 1, jnp.asarray(False), (~ok_fb) & (mu_c >= 20.0)

                return jax.lax.cond(ok_fast, _acc, _fb, operand=None)

            return jax.lax.cond(conv_now, lambda _: (st, k_n, qr_n, mu_c, it, jnp.asarray(True), jnp.asarray(False)), _lm, operand=None)

        st_f, k_f, qr_f, mu_f, it_f, _, _ = jax.lax.while_loop(
            cond_f, body_f, (state_ref, k_in, q_ref_in, jnp.clip(mu_in, 1.0e-6, 1.0e-3), jnp.int32(0), jnp.asarray(False), jnp.asarray(False))
        )
        _, g_e, h_e, xg_e = assemble_two_ring(st_f, k_f, top_y)
        d_e = jnp.maximum(jnp.diag(h_e), 1.0e-6)
        eq_e = jnp.max(jnp.abs(g_e.reshape(2, dpc)[:, :m]) / jnp.sqrt(d_e.reshape(2, dpc)[:, :m]))
        pg_e = jnp.max(jnp.abs(g_e.reshape(2, dpc)[:, m:]))
        rx = top_reaction(xg_e[0], top_y) + top_reaction(xg_e[1], top_y)
        return st_f, k_f, qr_f, mu_f, it_f, pg_e, rx, (eq_e <= 3.5e-4) & (pg_e <= 4.0e-4)

    n_st = len(closures)
    closures_j = jnp.asarray(closures, dtype=jnp.float64)
    init_top_j = jnp.asarray(initial_top, dtype=jnp.float64)

    @jax.jit
    def solve_full_path(s0):
        q0 = s0.reshape(2, dpc)[:, :m]
        k0 = eval_k_gn_two(q0)

        def _station(carry, idx):
            sc, vc, kc, qrc, muc, cp = carry
            ct = closures_j[idx]
            dc = ct - cp
            s1, k1, qr1, mu1, it1, pg1, rx1, ok1 = solve_one_substep(sc, vc, dc, init_top_j - ct, kc, qrc, muc, 20)

            def _acc1(_):
                return (s1, (s1 - sc) / jnp.maximum(dc, 1.0e-6), k1, qr1, mu1, ct), (s1, rx1, pg1, it1)

            def _ref2(_):
                dch = 0.5 * dc
                sm, km, qrm, mum, itm, _, _, okm = solve_one_substep(sc, vc, dch, init_top_j - (cp + dch), kc, qrc, muc, 24)
                vm = (sm - sc) / jnp.maximum(dch, 1.0e-6)
                s2, k2, qr2, mu2, it2, pg2, rx2, ok2 = solve_one_substep(sm, vm, dch, init_top_j - ct, km, qrm, mum, 24)

                def _acc2(_):
                    return (s2, (s2 - sm) / jnp.maximum(dch, 1.0e-6), k2, qr2, mu2, ct), (s2, rx2, pg2, it1 + itm + it2)

                def _ref4(_):
                    dcq = 0.25 * dc

                    def _qs(qc, qi):
                        sq, vq, kq, qrq, muq, ita = qc
                        cq = cp + (qi + 1) * dcq
                        sn, kn, qrn, mun, itn, pgn, rxn, _ = solve_one_substep(sq, vq, dcq, init_top_j - cq, kq, qrq, muq, 28)
                        return (sn, (sn - sq) / jnp.maximum(dcq, 1.0e-6), kn, qrn, mun, ita + itn), (pgn, rxn)

                    (s4, v4, k4, qr4, mu4, it4), (pgs4, rxs4) = jax.lax.scan(
                        _qs, (sc, vc, kc, qrc, muc, it1 + itm + it2), jnp.arange(4, dtype=jnp.int32)
                    )
                    return (s4, v4, k4, qr4, mu4, ct), (s4, rxs4[-1], pgs4[-1], it4)

                return jax.lax.cond(okm & ok2, _acc2, _ref4, operand=None)

            return jax.lax.cond(ok1, _acc1, _ref2, operand=None)

        _, (st_b, rx_b, pg_b, it_b) = jax.lax.scan(
            _station, (s0, jnp.zeros_like(s0), k0, q0, jnp.asarray(1.0e-5), jnp.asarray(0.0)), jnp.arange(n_st, dtype=jnp.int32)
        )
        return st_b, rx_b, pg_b, it_b

    z0 = jnp.zeros((total_dofs,), dtype=jnp.float64)
    w_res = solve_full_path(z0)
    jax.block_until_ready(w_res[0])
    jax.block_until_ready(rt["reconstruct_full_fields"](jnp.zeros((2 * n_st, m), dtype=jnp.float64)))

    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        out_p = solve_full_path(z0)
        jax.block_until_ready(out_p[0])
        times.append(time.perf_counter() - t0)
    solve_s = float(min(times))

    st_np = np.asarray(out_p[0]).reshape(n_st, 2, dpc)
    u_loc = np.asarray(rt["reconstruct_full_fields"](jnp.asarray(st_np[:, :, :m].reshape(-1, m)))).reshape(n_st, 2, len(rt["coordinates"]), 2)

    meshes = np.empty_like(u_loc)
    for s_i in range(n_st):
        for r_i in range(2):
            ang = geom["angles"][r_i] + st_np[s_i, r_i, m + 2] / MEAN_RADIUS
            ca, sa = math.cos(ang), math.sin(ang)
            rot = np.asarray([[ca, -sa], [sa, ca]])
            meshes[s_i, r_i] = geom["centres"][r_i] + st_np[s_i, r_i, m : m + 2] + (rt["coordinates"] + u_loc[s_i, r_i]) @ rot.T

    return {
        "geom": geom,
        "closures": closures,
        "online_solve_seconds": solve_s,
        "rx": np.asarray(out_p[1]),
        "meshes": meshes,
        "u_loc_norms": np.linalg.norm(u_loc, axis=-1),
        "total_iters": int(np.sum(np.asarray(out_p[3]))),
    }


###############################################################################
# Benchmark 2: 20-ring (5x4 staggered pack, 50% crush) pure-GPU contact solver
###############################################################################

def reaction_curve_accuracy_pct(c_mika, f_mika, c_fem, f_fem, c_max):
    """Compute full-stroke reaction-curve accuracy Acc_F (%) against coupled Q4 FEM."""
    cm = np.concatenate([[0.0], np.asarray(c_mika, dtype=np.float64)])
    fm = np.concatenate([[0.0], np.asarray(f_mika, dtype=np.float64)])
    cf = np.concatenate([[0.0], np.asarray(c_fem, dtype=np.float64)])
    ff = np.concatenate([[0.0], np.asarray(f_fem, dtype=np.float64)])
    c_end = min(float(cm[-1]), float(cf[-1]), float(c_max))
    grid = np.linspace(0.0, c_end, 401)
    fm_g = np.interp(grid, cm, fm)
    ff_g = np.interp(grid, cf, ff)
    l1_rel = float(np.trapezoid(np.abs(fm_g - ff_g), grid) / np.trapezoid(np.abs(ff_g), grid))
    return 100.0 * (1.0 - l1_rel)


def solve_twenty_ring_packing(rt, crush_fraction=0.50, max_pairs=76):
    """Solve 20-ring (5x4 staggered pack, 26,880 nodes, 53,760 eq. FEM DOFs) 50% vertical compression on GPU."""
    m = rt["m"]
    dpc = m + 3
    n_rings = 20
    n_b = 192
    total_dofs = n_rings * dpc
    r0_scale = float(MEAN_RADIUS)

    outer_xy_np = rt["coordinates"][rt["outer_nodes"]]
    r_max = float(np.max(np.linalg.norm(outer_xy_np, axis=1)))
    mean_edge = float(np.mean(np.linalg.norm(np.roll(outer_xy_np, -1, axis=0) - outer_xy_np, axis=1)))

    px, py = 2.02 * r_max, 1.78 * r_max
    c20, a20 = [], []
    for row in range(5):
        xo = 0.5 * px if (row % 2 == 1) else 0.0
        for col in range(4):
            c20.append([r_max + xo + col * px, r_max + row * py])
            a20.append(0.0 if (row + col) % 2 == 0 else math.pi / 4.0)
    centres_np = np.asarray(c20, dtype=np.float64)
    angles_np = np.asarray(a20, dtype=np.float64)
    box_width = float(np.max(centres_np[:, 0]) + r_max + 0.02)
    initial_top = float(np.max(centres_np[:, 1]) + r_max + 0.01)
    target_compression = crush_fraction * initial_top

    centres_j = jnp.asarray(centres_np, dtype=jnp.float64)
    angles_j = jnp.asarray(angles_np, dtype=jnp.float64)
    outer_xy_j = rt["outer_xy_j"]
    outer_w_j = rt["outer_w_j"]

    pair_stride = 3
    sub_idx_np = np.arange(0, n_b, pair_stride, dtype=np.int32)
    sub_idx = jnp.asarray(sub_idx_np, dtype=jnp.int32)
    n_sub = len(sub_idx_np)

    penalty = 10.0 * YOUNGS_MODULUS / mean_edge
    k_self = 0.30 * penalty * 3.0 * mean_edge * ((64.0 / float(n_sub)) ** 2)
    soft_dist_sq = (0.14 * mean_edge * float(pair_stride)) ** 2
    sqrt_half_pen_w_sub = jnp.sqrt(0.5 * penalty * float(pair_stride) * outer_w_j[sub_idx])
    eps_wall, eps_pair, eps_self, d_self = 1.0e-4, 1.0e-4, 1.0e-4, 0.204

    min_arc_sep = max(2, int(math.ceil(10.0 * n_sub / 64.0)))
    si_list, sj_list = [], []
    for a in range(n_sub):
        for b in range(a + 1, n_sub):
            if min(b - a, n_sub - (b - a)) >= min_arc_sep:
                si_list.append(a)
                sj_list.append(b)
    self_i_j = jnp.asarray(si_list, dtype=jnp.int32)
    self_j_j = jnp.asarray(sj_list, dtype=jnp.int32)

    all_i_np, all_j_np = np.triu_indices(n_rings, k=1)
    all_i_j = jnp.asarray(all_i_np, dtype=jnp.int32)
    all_j_j = jnp.asarray(all_j_np, dtype=jnp.int32)

    def eval_self_energy(y_loc):
        y_sub = y_loc[sub_idx]
        dist = jnp.sqrt(jnp.sum((y_sub[self_i_j] - y_sub[self_j_j]) ** 2, axis=1) + 1.0e-24)
        return 0.5 * k_self * jnp.sum(positive_c2(d_self - dist, eps_self) ** 2)

    def eval_self_assemble(y_loc, j_u_3):
        y_sub, j_u_sub = y_loc[sub_idx], j_u_3[sub_idx]
        diff = y_sub[self_i_j] - y_sub[self_j_j]
        dist = jnp.sqrt(jnp.sum(diff ** 2, axis=1) + 1.0e-24)
        nrm = diff / dist[:, None]
        pen, dpen = positive_c2_and_deriv(d_self - dist, eps_self)
        f_pair = (-k_self * pen * dpen)[:, None] * nrm
        f_y = jnp.zeros((n_sub, 2), dtype=y_loc.dtype).at[self_i_j].add(f_pair).at[self_j_j].add(-f_pair)
        m_p = (2.0 * k_self * (dpen ** 2))[:, None, None] * (nrm[:, :, None] * nrm[:, None, :])
        k_node = jnp.zeros((n_sub, 2, 2), dtype=y_loc.dtype).at[self_i_j].add(m_p).at[self_j_j].add(m_p)
        return 0.5 * k_self * jnp.sum(pen ** 2), jnp.einsum("sak,sa->k", j_u_sub, f_y), jnp.einsum("sai,sab,sbj->ij", j_u_sub, k_node, j_u_sub)

    def one_point_rho(pt_xy, master_sub, w_sqrt_pt):
        edges = jnp.roll(master_sub, -1, axis=0) - master_sub
        rel = pt_xy[None, :] - master_sub
        frac = smooth_clip_01(jnp.sum(rel * edges, axis=1) / jnp.maximum(jnp.sum(edges ** 2, axis=1), 1.0e-20), 1.0e-3)
        closest = master_sub + frac[:, None] * edges
        diff = pt_xy[None, :] - closest
        dist_sq = jnp.sum(diff ** 2, axis=1)
        normals = jnp.stack([edges[:, 1], -edges[:, 0]], axis=1)
        normals = normals / jnp.maximum(jnp.linalg.norm(normals, axis=1)[:, None], 1.0e-20)
        assoc_w = jax.nn.softmax(-(dist_sq - jax.lax.stop_gradient(jnp.min(dist_sq))) / soft_dist_sq)
        return w_sqrt_pt * positive_c2(-jnp.sum(assoc_w * jnp.sum(diff * normals, axis=1)), eps_pair)

    one_way_rho = jax.vmap(one_point_rho, in_axes=(0, None, 0))
    vg_one_way = jax.vmap(jax.value_and_grad(one_point_rho, argnums=(0, 1)), in_axes=(0, None, 0))
    sym_pair_rho = lambda o1, o2: jnp.concatenate([one_way_rho(o1, o2, sqrt_half_pen_w_sub), one_way_rho(o2, o1, sqrt_half_pen_w_sub)], axis=0)

    ring_dof_idx = jnp.arange(total_dofs, dtype=jnp.int32).reshape(n_rings, dpc)
    diag_r = jnp.repeat(ring_dof_idx[:, :, None], dpc, axis=2)
    diag_c = jnp.repeat(ring_dof_idx[:, None, :], dpc, axis=1)

    def total_energy_only(state, top_y, pairs_i, pairs_j, pair_mask):
        zr = state.reshape(n_rings, dpc)
        e_els = jax.vmap(rt["ring_energy_only"])(zr[:, :m])
        u_locs = jax.vmap(rt["ring_u_b"])(zr[:, :m])

        def _re(zi, eel, uloc, c0, a0):
            yloc = outer_xy_j + uloc
            ang = a0 + zi[m + 2] / r0_scale
            ca, sa = jnp.cos(ang), jnp.sin(ang)
            xg = c0 + zi[m : m + 2] + yloc @ jnp.asarray([[ca, -sa], [sa, ca]]).T
            psq = (
                positive_c2(-xg[:, 0], eps_wall) ** 2
                + positive_c2(xg[:, 0] - box_width, eps_wall) ** 2
                + positive_c2(-xg[:, 1], eps_wall) ** 2
                + positive_c2(xg[:, 1] - top_y, eps_wall) ** 2
            )
            return eel + eval_self_energy(yloc) + 0.5 * penalty * jnp.sum(outer_w_j * psq), xg[sub_idx]

        er, xsubs = jax.vmap(_re)(zr, e_els, u_locs, centres_j, angles_j)
        rhos = jax.vmap(sym_pair_rho)(xsubs[pairs_i], xsubs[pairs_j])
        return jnp.sum(er) + jnp.sum(0.5 * pair_mask * jnp.sum(rhos ** 2, axis=1))

    eval_k_gn_batch = jax.vmap(rt["ring_k_gn_only"])

    def assemble_gn_cached(state, k_gn_batch, top_y, pairs_i, pairs_j, pair_mask):
        zr = state.reshape(n_rings, dpc)
        e_els, f_qs, u_locs, j_ubs = jax.vmap(rt["ring_fast_force_and_ub"])(zr[:, :m])

        def _pr(zi, eel, fq, uloc, jub, kg, c0, a0):
            ang = a0 + zi[m + 2] / r0_scale
            ca, sa = jnp.cos(ang), jnp.sin(ang)
            rot = jnp.asarray([[ca, -sa], [sa, ca]])
            yloc = outer_xy_j + uloc
            xg = c0 + zi[m : m + 2] + yloc @ rot.T
            ju3 = jub.reshape(n_b, 2, m)
            esf, fq_sf, kq_sf = eval_self_assemble(yloc, ju3)

            bq = jnp.einsum("ab,nbk->nak", rot, ju3)
            btx = jnp.broadcast_to(jnp.asarray([1.0, 0.0], dtype=zi.dtype)[None, :, None], (n_b, 2, 1))
            bty = jnp.broadcast_to(jnp.asarray([0.0, 1.0], dtype=zi.dtype)[None, :, None], (n_b, 2, 1))
            dsth = jnp.stack([-sa * yloc[:, 0] - ca * yloc[:, 1], ca * yloc[:, 0] - sa * yloc[:, 1]], axis=1)[:, :, None] / r0_scale
            b3 = jnp.concatenate([bq, btx, bty, dsth], axis=2)
            bm = b3.reshape(2 * n_b, dpc)

            pl, dpl = positive_c2_and_deriv(-xg[:, 0], eps_wall)
            pr, dpr = positive_c2_and_deriv(xg[:, 0] - box_width, eps_wall)
            pb, dpb = positive_c2_and_deriv(-xg[:, 1], eps_wall)
            pt, dpt = positive_c2_and_deriv(xg[:, 1] - top_y, eps_wall)
            ew = 0.5 * penalty * jnp.sum(outer_w_j * (pl ** 2 + pr ** 2 + pb ** 2 + pt ** 2))
            fn = jnp.stack([penalty * outer_w_j * (-pl * dpl + pr * dpr), penalty * outer_w_j * (-pb * dpb + pt * dpt)], axis=1).reshape(2 * n_b)
            dn = jnp.stack([penalty * outer_w_j * (dpl ** 2 + dpr ** 2), penalty * outer_w_j * (dpb ** 2 + dpt ** 2)], axis=1).reshape(2 * n_b)

            gi = jnp.concatenate([fq + fq_sf, jnp.zeros((3,), dtype=zi.dtype)]) + bm.T @ fn
            ki = jnp.zeros((dpc, dpc), dtype=zi.dtype).at[:m, :m].set(kg + kq_sf) + bm.T @ (dn[:, None] * bm)
            return eel + esf + ew, gi, ki, xg, bm, xg[sub_idx], b3[sub_idx].reshape(2 * n_sub, dpc)

        er, gr, kr, xgs, bms, xsubs, bsubs = jax.vmap(_pr)(zr, e_els, f_qs, u_locs, j_ubs, k_gn_batch, centres_j, angles_j)

        def _pp(o1, o2, b1, b2, pmk):
            r12, (gp12, gm12) = vg_one_way(o1, o2, sqrt_half_pen_w_sub)
            r21, (gp21, gm21) = vg_one_way(o2, o1, sqrt_half_pen_w_sub)
            b13, b23 = b1.reshape(n_sub, 2, dpc), b2.reshape(n_sub, 2, dpc)
            jp = jnp.concatenate(
                [
                    jnp.concatenate([jnp.einsum("sa,sak->sk", gp12, b13), jnp.einsum("sma,mak->sk", gm12, b23)], axis=1),
                    jnp.concatenate([jnp.einsum("sma,mak->sk", gm21, b13), jnp.einsum("sa,sak->sk", gp21, b23)], axis=1),
                ],
                axis=0,
            )
            rho = jnp.concatenate([r12, r21], axis=0)
            return 0.5 * pmk * jnp.sum(rho ** 2), pmk * (jp.T @ rho), pmk * (jp.T @ jp)

        ep, gp, kp = jax.vmap(_pp)(xsubs[pairs_i], xsubs[pairs_j], bsubs[pairs_i], bsubs[pairs_j], pair_mask)
        pdofs = jnp.concatenate([ring_dof_idx[pairs_i], ring_dof_idx[pairs_j]], axis=1)
        pr_i = jnp.repeat(pdofs[:, :, None], 2 * dpc, axis=2)
        pc_i = jnp.repeat(pdofs[:, None, :], 2 * dpc, axis=1)
        g_glob = gr.reshape(-1).at[pdofs.ravel()].add(gp.ravel())
        h_gn = jnp.zeros((total_dofs, total_dofs), dtype=state.dtype).at[diag_r.ravel(), diag_c.ravel()].add(kr.ravel()).at[pr_i.ravel(), pc_i.ravel()].add(kp.ravel())
        return jnp.sum(er) + jnp.sum(ep), g_glob, h_gn, xgs, bms

    pose_mask_1d = jnp.zeros((n_rings, dpc), dtype=jnp.float64).at[:, m:].set(1.0).reshape(-1)
    prox_gamma = 5.0e-7

    def step_objective(st, st_ref, top_y, pi, pj, pm):
        dzp = (st - st_ref) * pose_mask_1d
        return total_energy_only(st, top_y, pi, pj, pm) + 0.5 * prox_gamma * jnp.sum(dzp ** 2)

    def gpu_pair_pen(sl, ma):
        edges = jnp.roll(ma, -1, axis=0) - ma
        fr = jnp.clip(jnp.sum((sl[:, None, :] - ma[None, :, :]) * edges[None, :, :], axis=2) / jnp.maximum(jnp.sum(edges ** 2, axis=1)[None, :], 1.0e-20), 0.0, 1.0)
        cl = ma[None, :, :] + fr[:, :, None] * edges[None, :, :]
        d2 = jnp.sum((sl[:, None, :] - cl) ** 2, axis=2)
        seg = jnp.argmin(d2, axis=1)
        sel_cl = jnp.take_along_axis(cl, seg[:, None, None], axis=1)[:, 0, :]
        min_d2 = jnp.take_along_axis(d2, seg[:, None], axis=1)[:, 0]
        se = edges[seg]
        nrm = jnp.stack([se[:, 1], -se[:, 0]], axis=1) / jnp.maximum(jnp.linalg.norm(se, axis=1)[:, None], 1.0e-20)
        return jnp.max(jnp.where(min_d2 < 0.0064, jnp.maximum(-jnp.sum((sl - sel_cl) * nrm, axis=1), 0.0), 0.0))

    def gpu_select_active_pairs(x_globs):
        mins, maxs = jnp.min(x_globs, axis=1), jnp.max(x_globs, axis=1)
        mi, mj, xi, xj = mins[all_i_j], mins[all_j_j], maxs[all_i_j], maxs[all_j_j]
        dx_g = jnp.maximum(0.0, jnp.maximum(mi[:, 0] - xj[:, 0], mj[:, 0] - xi[:, 0]))
        dy_g = jnp.maximum(0.0, jnp.maximum(mi[:, 1] - xj[:, 1], mj[:, 1] - xi[:, 1]))
        neg_d, sel = jax.lax.top_k(-jnp.sqrt(dx_g ** 2 + dy_g ** 2), max_pairs)
        return all_i_j[sel], all_j_j[sel], ((-neg_d) < 0.42).astype(jnp.float64)

    def solve_one_step_inner(st_prev, dz_vel_prev, xg_prev, k_in, qref_in, mu_in, h_prev, top_y, pi, pj, pm, pose_tol, eq_tol, max_iters, trust_dx):
        dc_step = jnp.maximum(h_prev - top_y, 0.0)
        y_frac = jnp.clip((jnp.mean(xg_prev, axis=1)[:, 1] - r_max) / jnp.maximum(h_prev - 2.0 * r_max, r_max), 0.0, 1.0)
        dz_aff = jnp.zeros((n_rings, dpc), dtype=jnp.float64).at[:, m + 1].set(-dc_step * y_frac).reshape(-1)
        dz_sec_raw = dc_step * dz_vel_prev
        dz_sec = dz_sec_raw / jnp.maximum(1.0, jnp.max(jnp.abs(dz_sec_raw)) / jnp.maximum(2.2 * dc_step, 0.025))
        has_vel = jnp.max(jnp.abs(dz_vel_prev)) > 1.0e-8
        pred_cands = jnp.stack(
            [
                st_prev + 0.55 * dz_aff,
                st_prev + 0.85 * dz_aff,
                st_prev + 1.00 * dz_aff,
                jnp.where(has_vel, st_prev + 0.70 * dz_sec, st_prev + 0.70 * dz_aff),
                jnp.where(has_vel, st_prev + 0.95 * dz_sec, st_prev + 0.95 * dz_aff),
            ],
            axis=0,
        )
        st_ref = pred_cands[jnp.argmin(jax.vmap(lambda sc: total_energy_only(sc, top_y, pi, pj, pm))(pred_cands))]

        def eval_conv(g_vec, h_mat):
            dd = jnp.maximum(jnp.diag(h_mat), 1.0e-5)
            gr, dr = g_vec.reshape(n_rings, dpc), dd.reshape(n_rings, dpc)
            return dd, jnp.max(jnp.abs(gr[:, :m]) / jnp.sqrt(dr[:, :m])), jnp.max(jnp.abs(gr[:, m:]))

        def cap_step(dz_raw, b4):
            dx_n = jnp.einsum("riak,rk->ria", b4, dz_raw.reshape(n_rings, dpc))
            sc = jnp.maximum(1.0, jnp.maximum(jnp.max(jnp.linalg.norm(dx_n, axis=2)) / trust_dx, jnp.max(jnp.abs(dz_raw)) / (1.5 * trust_dx)))
            return dz_raw / sc

        def cond_fn(carry):
            _, _, _, _, it, conv_ok, stalled = carry
            return (it < max_iters) & (~conv_ok) & (~stalled)

        def body_fn(carry):
            st, k_c, qref_k, mu_c, it, _, _ = carry
            qr = st.reshape(n_rings, dpc)[:, :m]
            need_k = jnp.max(jnp.abs(qr - qref_k)) > 1.0e-2
            k_n = jax.lax.cond(need_k, eval_k_gn_batch, lambda _: k_c, qr)
            qref_n = jnp.where(need_k, qr, qref_k)

            eph, gph, hgn, _, bms = assemble_gn_cached(st, k_n, top_y, pi, pj, pm)
            dzp = (st - st_ref) * pose_mask_1d
            e0 = eph + 0.5 * prox_gamma * jnp.sum(dzp ** 2)
            g = gph + prox_gamma * dzp
            htot = 0.5 * (hgn + hgn.T) + jnp.diag(prox_gamma * pose_mask_1d)
            dd, eq_q, pose_g = eval_conv(g, htot)
            conv_now = (eq_q <= eq_tol) & (pose_g <= pose_tol)

            def _lm(_):
                b4 = bms.reshape(n_rings, n_b, 2, dpc)
                reg_d = jnp.maximum(mu_c * dd, 1.0e-8)
                dz_lm = cap_step(jsla.cho_solve(jsla.cho_factor(htot + jnp.diag(reg_d), lower=True), -g), b4)
                slp_lm = jnp.dot(g, dz_lm)
                ulp = 1.0e-14 * jnp.maximum(jnp.abs(e0), 1.0e-6)
                st_fast = st + dz_lm
                e_fast = step_objective(st_fast, st_ref, top_y, pi, pj, pm)
                ok_fast = jnp.isfinite(e_fast) & (slp_lm < 0.0) & (e_fast <= e0 + 1.0e-4 * slp_lm + ulp)

                def _acc(_):
                    pred_red = jnp.maximum(-(slp_lm + 0.5 * jnp.dot(dz_lm, htot @ dz_lm + reg_d * dz_lm)), 1.0e-30)
                    rho = (e0 - e_fast) / pred_red
                    mu_nx = jnp.where(rho > 0.65, jnp.maximum(1.0e-7, 0.28 * mu_c), jnp.where(rho < 0.25, jnp.minimum(10.0, 3.0 * mu_c), mu_c))
                    return st_fast, k_n, qref_n, mu_nx, it + 1, jnp.asarray(False), jnp.asarray(False)

                def _fb(_):
                    p_sd = -g / dd
                    tau_sd = jnp.sum(-g * p_sd) / jnp.maximum(jnp.sum(p_sd * (htot @ p_sd)), 1.0e-30)
                    dz_cp = cap_step(tau_sd * p_sd, b4)
                    fb_dirs = jnp.stack([0.35 * dz_lm, 0.5 * (dz_cp + dz_lm), dz_cp, 0.25 * dz_cp], axis=0)
                    fb_trs = st[None, :] + fb_dirs
                    fb_es = jax.vmap(lambda tr: step_objective(tr, st_ref, top_y, pi, pj, pm))(fb_trs)
                    fb_slps = jnp.einsum("d,kd->k", g, fb_dirs)
                    fb_v = jnp.isfinite(fb_es) & (fb_slps < 0.0) & (fb_es <= e0 + 1.0e-4 * fb_slps + ulp)
                    ok_fb = jnp.any(fb_v)
                    st_nx = jnp.where(ok_fb, fb_trs[jnp.argmin(jnp.where(fb_v, fb_es, jnp.inf))], st)
                    mu_nx = jnp.where(ok_fb, jnp.minimum(10.0, jnp.maximum(5.0 * mu_c, 5.0e-5)), jnp.minimum(25.0, jnp.maximum(15.0 * mu_c, 5.0e-3)))
                    return st_nx, k_n, qref_n, mu_nx, it + 1, jnp.asarray(False), (~ok_fb) & (mu_c >= 10.0)

                return jax.lax.cond(ok_fast, _acc, _fb, operand=None)

            return jax.lax.cond(conv_now, lambda _: (st, k_n, qref_n, mu_c, it, jnp.asarray(True), jnp.asarray(False)), _lm, operand=None)

        st_f, k_f, qref_f, mu_f, it_f, _, _ = jax.lax.while_loop(
            cond_fn, body_fn, (st_ref, k_in, qref_in, jnp.clip(mu_in, 1.0e-6, 5.0e-4), jnp.int32(0), jnp.asarray(False), jnp.asarray(False))
        )
        _, g_e, h_e, xg_e, _ = assemble_gn_cached(st_f, k_f, top_y, pi, pj, pm)
        _, eq_e, pg_e = eval_conv(g_e, h_e)
        wp = jnp.maximum(
            jnp.maximum(jnp.max(jnp.maximum(-xg_e[:, :, 0], 0.0)), jnp.max(jnp.maximum(xg_e[:, :, 0] - box_width, 0.0))),
            jnp.maximum(jnp.max(jnp.maximum(-xg_e[:, :, 1], 0.0)), jnp.max(jnp.maximum(xg_e[:, :, 1] - top_y, 0.0))),
        )
        mp = jnp.maximum(wp, jnp.max(pm * jnp.maximum(jax.vmap(gpu_pair_pen)(xg_e[pi], xg_e[pj]), jax.vmap(gpu_pair_pen)(xg_e[pj], xg_e[pi]))))
        ptw, dptw = positive_c2_and_deriv(xg_e[:, :, 1] - top_y, eps_wall)
        rx_top = jnp.sum(penalty * outer_w_j[None, :] * ptw * dptw)
        return st_f, k_f, qref_f, mu_f, it_f, pg_e, eq_e, mp, rx_top, xg_e

    max_hist, max_outer_calls = 256, 340
    target_c_j = jnp.asarray(target_compression, dtype=jnp.float64)
    init_top_j = jnp.asarray(initial_top, dtype=jnp.float64)
    init_x_globs_j = jnp.asarray(
        np.stack(
            [centres_np[i] + outer_xy_np @ np.asarray([[math.cos(angles_np[i]), -math.sin(angles_np[i])], [math.sin(angles_np[i]), math.cos(angles_np[i])]]).T for i in range(n_rings)],
            axis=0,
        ),
        dtype=jnp.float64,
    )

    @jax.jit
    def solve_full_path_gpu(s0, dc_nom, min_dc, pose_tol, eq_tol, max_iters, trust_dx):
        q0 = s0.reshape(n_rings, dpc)[:, :m]
        k0 = eval_k_gn_batch(q0)

        def p_cond(pc):
            _, _, _, _, _, _, c_cur, _, n_acc, n_rej, _, _, _ = pc
            return (c_cur < target_c_j - 1.0e-12) & ((n_acc + n_rej) < max_outer_calls) & (n_acc < max_hist)

        def p_body(pc):
            st_c, vel_c, xg_c, k_c, qr_c, mu_c, c_c, dc, n_acc, n_rej, tot_it, c_buf, rx_buf = pc
            c_cand = jnp.minimum(target_c_j, c_c + dc)
            dc_eff = c_cand - c_c
            pi_j, pj_j, pm_j = gpu_select_active_pairs(xg_c)
            st_n, k_n, qr_n, mu_n, nit, ginf, eq_e, mpen, rxt, xg_n = solve_one_step_inner(
                st_c, vel_c, xg_c, k_c, qr_c, mu_c, init_top_j - c_c, init_top_j - c_cand, pi_j, pj_j, pm_j, pose_tol, eq_tol, max_iters, trust_dx
            )
            ok = jnp.isfinite(ginf) & (ginf <= 1.8 * pose_tol) & (eq_e <= 1.8 * eq_tol) & (mpen < 0.0080)
            rej = (~ok) & (dc > min_dc * 1.15)

            def _on_rej(_):
                return st_c, vel_c, xg_c, k_c, qr_c, mu_c, c_c, jnp.maximum(min_dc, 0.5 * dc), n_acc, n_rej + 1, tot_it + nit, c_buf, rx_buf

            def _on_acc(_):
                dc_nx = jnp.where((ginf <= pose_tol) & (nit <= max_iters // 2), jnp.minimum(dc_nom, dc * 1.25), jnp.where(ginf <= 1.2 * pose_tol, dc, jnp.maximum(min_dc, dc * 0.80)))
                return (
                    st_n, (st_n - st_c) / jnp.maximum(dc_eff, 1.0e-6), xg_n, k_n, qr_n, mu_n, c_cand, dc_nx,
                    n_acc + 1, n_rej, tot_it + nit, c_buf.at[n_acc].set(c_cand), rx_buf.at[n_acc].set(rxt),
                )

            return jax.lax.cond(rej, _on_rej, _on_acc, operand=None)

        z_buf = jnp.zeros((max_hist,), dtype=jnp.float64)
        p_out = jax.lax.while_loop(
            p_cond, p_body,
            (s0, jnp.zeros_like(s0), init_x_globs_j, k0, q0, jnp.asarray(1.0e-5, dtype=jnp.float64), jnp.asarray(0.0, dtype=jnp.float64), dc_nom, jnp.int32(0), jnp.int32(0), jnp.int32(0), z_buf, z_buf),
        )
        st_e, _, xg_e, k_e, qr_e, mu_e, c_e, _, n_acc_e, _, tot_it_e, c_b, rx_b = p_out
        top_fin = init_top_j - c_e
        pi_f, pj_f, pm_f = gpu_select_active_pairs(xg_e)
        st_pol, _, _, _, nit_pol, _, _, _, rxt_pol, _ = solve_one_step_inner(
            st_e, jnp.zeros_like(st_e), xg_e, k_e, qr_e, mu_e, top_fin, top_fin, pi_f, pj_f, pm_f,
            jnp.asarray(4.0e-4, dtype=jnp.float64), jnp.asarray(3.0e-4, dtype=jnp.float64), jnp.int32(36), jnp.asarray(0.055, dtype=jnp.float64),
        )
        last_i = jnp.maximum(n_acc_e - 1, 0)
        return st_pol, n_acc_e, tot_it_e + nit_pol, c_b, rx_b.at[last_i].set(rxt_pol)

    s0 = jnp.zeros((total_dofs,), dtype=jnp.float64)
    args_j = (
        s0,
        jnp.asarray(0.095, dtype=jnp.float64),
        jnp.asarray(0.015, dtype=jnp.float64),
        jnp.asarray(1.0e-3, dtype=jnp.float64),
        jnp.asarray(6.0e-4, dtype=jnp.float64),
        jnp.asarray(36, dtype=jnp.int32),
        jnp.asarray(0.065, dtype=jnp.float64),
    )
    w_out = solve_full_path_gpu(*args_j)
    jax.block_until_ready(w_out[0])
    jax.block_until_ready(rt["reconstruct_full_fields"](jnp.zeros((4, m), dtype=jnp.float64)))

    run_times = []
    out_res = None
    for _ in range(3):
        t0 = time.perf_counter()
        out_res = solve_full_path_gpu(*args_j)
        jax.block_until_ready(out_res[0])
        run_times.append(time.perf_counter() - t0)
    solve_s = float(min(run_times))

    st_fin, n_acc_j, tot_it_j, c_buf_j, rx_buf_j = out_res
    n_acc = int(n_acc_j)
    comp_hist = np.asarray(c_buf_j)[:n_acc]
    rx_hist = np.asarray(rx_buf_j)[:n_acc]

    sr = np.asarray(st_fin).reshape(n_rings, dpc)
    u_loc_all = np.asarray(rt["reconstruct_full_fields"](jnp.asarray(sr[:, :m])))
    final_meshes = np.empty((n_rings, len(rt["coordinates"]), 2), dtype=np.float64)
    for i in range(n_rings):
        ang = angles_np[i] + sr[i, m + 2] / r0_scale
        ca, sa = math.cos(ang), math.sin(ang)
        final_meshes[i] = centres_np[i] + sr[i, m : m + 2] + (rt["coordinates"] + u_loc_all[i]) @ np.asarray([[ca, -sa], [sa, ca]]).T

    return {
        "box_width": box_width,
        "initial_top": initial_top,
        "total_compression": float(comp_hist[-1]),
        "online_solve_seconds": solve_s,
        "accepted_steps": n_acc,
        "total_iters": int(tot_it_j),
        "comp": comp_hist,
        "rx": rx_hist,
        "final_meshes": final_meshes,
        "final_unorms": np.linalg.norm(u_loc_all, axis=-1),
    }


###############################################################################
# Visualization and main entry point
###############################################################################

def plot_contact_results(rt, res_2, fem_ref, res_20, save_path):
    """Plot 2-ring reaction curve vs fine Q4 FEM and deformed multi-ring Q4 meshes."""
    elems = rt["elements"]
    ncols = 3 if (res_2 is not None and res_20 is not None) else 2
    fig, axes = plt.subplots(1, ncols, figsize=(4.5 * ncols, 4.0), dpi=160)
    col = 0

    if res_2 is not None:
        ax = axes[col]
        if fem_ref is not None and "fine_c" in fem_ref:
            ax.plot(fem_ref["fine_c"], 1000.0 * fem_ref["fine_rx"], "k-", lw=1.8, label="Coupled Q4 FEM")
        ax.plot(res_2["closures"], 1000.0 * res_2["rx"], "r--o", ms=3, lw=1.5, label="MIKA J^T J Twin")
        ax.set_xlabel("Top-Wall Closure c (m)")
        ax.set_ylabel("Top Reaction Force (mN)")
        ax.set_title("2-Ring Sloped Buckling Reaction", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
        col += 1

        ax = axes[col]
        vmax2 = max(float(res_2["u_loc_norms"][-1].max()), 1e-6)
        for r_i in range(2):
            xy = res_2["meshes"][-1, r_i]
            val = np.mean(res_2["u_loc_norms"][-1, r_i][elems], axis=1)
            poly = PolyCollection(xy[elems], array=val, cmap="jet", edgecolors="none")
            poly.set_clim(0.0, vmax2)
            ax.add_collection(poly)
        bw2 = res_2["geom"]["box_width"]
        top2 = res_2["geom"]["initial_top"] - res_2["closures"][-1]
        ax.plot([0, bw2], [0, bw2 * math.tan(res_2["geom"]["slope_rad"])], "k-", lw=1.5)
        ax.plot([0, bw2], [top2, top2], "k-", lw=1.5)
        ax.set_xlim(-0.05, bw2 + 0.05)
        ax.set_ylim(-0.05, res_2["geom"]["initial_top"] + 0.05)
        ax.set_aspect("equal")
        ax.set_title("2-Ring Deformed Mesh (c = 1.20 m)", fontsize=10)
        ax.axis("off")
        plt.colorbar(poly, ax=ax, fraction=0.046, pad=0.04)
        col += 1

    if res_20 is not None:
        ax = axes[col]
        vmax20 = max(float(res_20["final_unorms"].max()), 1e-6)
        for r_i in range(20):
            xy = res_20["final_meshes"][r_i]
            val = np.mean(res_20["final_unorms"][r_i][elems], axis=1)
            poly = PolyCollection(xy[elems], array=val, cmap="jet", edgecolors="none")
            poly.set_clim(0.0, vmax20)
            ax.add_collection(poly)
        bw20 = res_20["box_width"]
        top20 = res_20["initial_top"] - res_20["total_compression"]
        ax.plot([0, bw20, bw20, 0, 0], [0, 0, top20, top20, 0], "k-", lw=1.5)
        ax.set_xlim(-0.1, bw20 + 0.1)
        ax.set_ylim(-0.1, top20 + 0.2)
        ax.set_aspect("equal")
        ax.set_title("20-Ring 50% Compression (c = 4.72 m)", fontsize=10)
        ax.axis("off")
        plt.colorbar(poly, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    if not PRETRAINED_CKPT.is_file():
        print(f"Missing pretrained checkpoint: {PRETRAINED_CKPT}")
        print("Please download Hyperelastic_Contact_2D.npz into Checkpoints/JAX/.")
        sys.exit(1)

    bundle = load_checkpoint(PRETRAINED_CKPT)
    rt = build_mika_runtime(bundle)
    print(
        f"2D Hyperelastic Multi-Ring MIKA J^T J Contact Solver | Parameters: {parameter_count(bundle):,} | "
        f"Modes/Ring: {rt['m']} (+3 rigid pose DOFs)"
    )

    fem_ref = {}
    if DATA_PATH.is_file():
        with np.load(DATA_PATH, allow_pickle=False) as d:
            if "tworing_fem_snap_meshes" in d.files:
                fem_ref.update(
                    {
                        "fine_c": d["tworing_fem_fine_closures"].astype(np.float64),
                        "fine_rx": d["tworing_fem_fine_rx"].astype(np.float64),
                        "fem_rx_30": d["tworing_fem_rx"].astype(np.float64),
                        "fem_snaps": d["tworing_fem_snap_meshes"].astype(np.float64),
                        "init_meshes": d["tworing_init_meshes"].astype(np.float64),
                    }
                )
            if "twentyring_fem_comp" in d.files:
                fem_ref.update(
                    {
                        "fem20_c": d["twentyring_fem_comp"].astype(np.float64),
                        "fem20_rx": d["twentyring_fem_rx_top"].astype(np.float64),
                    }
                )

    res_2, res_20 = None, None
    if BENCHMARK in ("both", "2ring"):
        res_2 = solve_two_ring_sloped_buckling(rt)
        msg = f"2-Ring 18-deg Sloped Buckling | Online GPU Solve: {res_2['online_solve_seconds']:.4f} s ({res_2['total_iters']} GN iters)"
        if "fem_snaps" in fem_ref:
            snap_ids = [4, 9, 19, 29]
            u_mika = res_2["meshes"][snap_ids] - fem_ref["init_meshes"][None, :, :, :]
            u_fem = fem_ref["fem_snaps"] - fem_ref["init_meshes"][None, :, :, :]
            u_rel_l2 = float(np.linalg.norm(u_mika - u_fem) / np.linalg.norm(u_fem))
            acc_f2 = reaction_curve_accuracy_pct(res_2["closures"], res_2["rx"], res_2["closures"], fem_ref["fem_rx_30"], 1.20)
            msg += f" | Path u Rel L2: {u_rel_l2 * 100:.2f}% | Reaction Curve Acc_F: {acc_f2:.1f}%"
        print(msg)

    if BENCHMARK in ("both", "20ring"):
        res_20 = solve_twenty_ring_packing(rt)
        msg20 = (
            f"20-Ring 5x4 Cellular Pack (50% crush, 26,880 nodes, 53,760 eq. FEM DOFs) | "
            f"Online GPU Solve: {res_20['online_solve_seconds']:.2f} s ({res_20['accepted_steps']} steps) | "
            f"Final Top Reaction: {1000.0 * res_20['rx'][-1]:.2f} mN"
        )
        if "fem20_c" in fem_ref:
            acc_f20 = reaction_curve_accuracy_pct(res_20["comp"], res_20["rx"], fem_ref["fem20_c"], fem_ref["fem20_rx"], res_20["total_compression"])
            msg20 += f" | Reaction Curve Acc_F vs Coupled Q4 FEM: {acc_f20:.1f}%"
        print(msg20)

    fig_path = OUTPUT_DIR / "contact_preview.png"
    plot_contact_results(rt, res_2, fem_ref, res_20, fig_path)
    print(f"Saved multi-ring contact preview to {fig_path}")


if __name__ == "__main__":
    main()
