# Authors: Haolin Li, Chuanjie Cui, Yuyang Miao, Jinshuai Bai, Yuantong Gu, Weiqiu Chen
# Date: 2026-12-10
# Description: Train and evaluate the 2D hyperelastic annulus MIKA boundary potential and interior field twin.

import math
from pathlib import Path
import sys

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from matplotlib.collections import PolyCollection
import matplotlib.pyplot as plt
import numpy as np

try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda x, **kwargs: x

TASK_ROOT = Path(__file__).resolve().parent
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from model import (
    FIELD_BLOCKS,
    FIELD_HEADS,
    FIELD_WIDTH,
    MANIFOLD_BLOCKS,
    MANIFOLD_WIDTH,
    POTENTIAL_BLOCKS,
    POTENTIAL_HEADS,
    POTENTIAL_OUT_CHANNELS,
    POTENTIAL_RANK,
    POTENTIAL_WIDTH,
    apply_mlp_and_jac_1d,
    apply_smooth_mlp,
    decode_boundary_u,
    eval_super_element,
    init_field_decoder,
    init_manifold_decoder,
    init_potential_network,
    load_checkpoint,
    parameter_count,
    predict_full_field_from_ub,
    predict_r_aux,
    save_checkpoint,
)

###############################################################################
# Configuration
###############################################################################

REPO_ROOT = TASK_ROOT.parents[1]
DATA_PATH = REPO_ROOT / "Datasets" / "Hyperelastic_Contact_2D.npz"
PRETRAINED_CKPT = REPO_ROOT / "Checkpoints" / "JAX" / "Hyperelastic_Contact_2D.npz"

# Set RUN_TRAINING = False to evaluate the pretrained checkpoint directly,
# or RUN_TRAINING = True to train all 3 modules from scratch.
RUN_TRAINING = False

MANIFOLD_EPOCHS = 350
POTENTIAL_EPOCHS = 600
FIELD_EPOCHS = 450
LEARNING_RATE = 2.5e-3
SEED = 20261125

OUTPUT_DIR = TASK_ROOT / "outputs"
TRAINED_CKPT_DIR = TASK_ROOT / "checkpoints_trained"


###############################################################################
# Dataset loading and AdamW optimizer
###############################################################################

def load_dataset(data_path):
    """Load the single-ring hyperelastic Schur-manifold dataset."""
    if not data_path.is_file():
        print(f"Missing dataset: {data_path}")
        print("Please download Hyperelastic_Contact_2D.npz and place it in the Datasets/ folder.")
        sys.exit(1)

    with np.load(data_path, allow_pickle=False) as d:
        split = d["split"].astype(np.uint8)
        tr_idx = np.flatnonzero(split == 0)
        va_idx = np.flatnonzero(split == 1)
        te_idx = np.flatnonzero(split == 2)

        coordinates = d["coordinates"].astype(np.float64)
        ufull_all = d["u_full"].astype(np.float64)
        k160_all = d["k_160"]

        data = {
            "coordinates": coordinates,
            "elements": d["elements"].astype(np.int32),
            "outer_nodes": d["outer_nodes"].astype(np.int32),
            "interior_nodes": d["interior_nodes"].astype(np.int32),
            "outer_weights": d["outer_weights"].astype(np.float64),
            "modal_dim": int(d["modal_dim"]),
            "aux_dim": int(d["aux_dim"]),
            "lambda_0": d["lambda_0"].astype(np.float64),
            "phi_m": d["phi_m"].astype(np.float64),
            "phi_aux": d["phi_aux"].astype(np.float64),
            "harmonic_lift": d["harmonic_lift"].astype(np.float64),
            "d4_q_ops": d["d4_q_ops"].astype(np.float64),
            "d4_aux_ops": d["d4_aux_ops"].astype(np.float64),
            "coord_scale": float(np.max(np.abs(coordinates))),
            "disp_scale": float(np.max(np.abs(ufull_all[tr_idx]))),
            "q": d["q"].astype(np.float64),
            "r_aux": d["r_aux"].astype(np.float64),
            "energy": d["energy"].astype(np.float64),
            "f_160": d["f_160"].astype(np.float64),
            "k_160": k160_all,
            "u_full": ufull_all,
            "tr_idx": tr_idx,
            "va_idx": va_idx,
            "te_idx": te_idx,
        }
    return data


def init_adamw(params):
    """Initialize AdamW optimizer moment buffers."""
    return {
        "step": jnp.asarray(0, dtype=jnp.int32),
        "m": jax.tree_util.tree_map(jnp.zeros_like, params),
        "v": jax.tree_util.tree_map(jnp.zeros_like, params),
    }


def adamw_update(params, grads, opt_state, lr, weight_decay=1.0e-4, grad_clip=2.0):
    """Clipped AdamW parameter update."""
    grad_sq = sum(jnp.sum(g ** 2) for g in jax.tree_util.tree_leaves(grads))
    scale = jnp.minimum(1.0, grad_clip / jnp.sqrt(grad_sq + 1.0e-30))
    grads = jax.tree_util.tree_map(lambda g: g * scale, grads)

    step = opt_state["step"] + 1
    b1, b2, eps = 0.9, 0.999, 1.0e-8
    m_new = jax.tree_util.tree_map(lambda m0, g: b1 * m0 + (1.0 - b1) * g, opt_state["m"], grads)
    v_new = jax.tree_util.tree_map(lambda v0, g: b2 * v0 + (1.0 - b2) * (g ** 2), opt_state["v"], grads)
    m_hat = jax.tree_util.tree_map(lambda m0: m0 / (1.0 - b1 ** step), m_new)
    v_hat = jax.tree_util.tree_map(lambda v0: v0 / (1.0 - b2 ** step), v_new)

    def _upd(p, mh, vh):
        decay = weight_decay if p.ndim >= 2 else 0.0
        return p * (1.0 - lr * decay) - lr * mh / (jnp.sqrt(vh) + eps)

    return jax.tree_util.tree_map(_upd, params, m_hat, v_hat), {"step": step, "m": m_new, "v": v_new}


def cosine_lr(step, total_steps, lr_max, lr_min_ratio=0.02):
    """Cosine learning-rate decay."""
    progress = min(max(step / max(total_steps - 1, 1), 0.0), 1.0)
    return lr_max * (lr_min_ratio + (1.0 - lr_min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))


###############################################################################
# Single-ring evaluation and visualization
###############################################################################

def build_q_targets(manifold_params, m, q_arr, f160_arr, k160_arr):
    """Project 161-mode boundary forces and tangent stiffnesses onto the m-mode manifold."""
    @jax.jit
    def _batch(qb, fb, kb):
        def _one(q, f160, k160):
            g_jac = jax.jacrev(lambda z: predict_r_aux(manifold_params, z))(q)
            j_160 = jnp.concatenate([jnp.eye(m, dtype=q.dtype), g_jac], axis=0)
            f_q = j_160.T @ f160
            k_q = 0.5 * ((j_160.T @ (k160 @ j_160)) + (j_160.T @ (k160 @ j_160)).T)
            return f_q, k_q

        return jax.vmap(_one)(qb, fb, kb)

    fs, ks = [], []
    for i0 in range(0, len(q_arr), 128):
        fb, kb = _batch(
            jnp.asarray(q_arr[i0 : i0 + 128]),
            jnp.asarray(f160_arr[i0 : i0 + 128]),
            jnp.asarray(k160_arr[i0 : i0 + 128], dtype=jnp.float64),
        )
        fs.append(np.asarray(fb))
        ks.append(np.asarray(kb))
    return np.concatenate(fs, axis=0), np.concatenate(ks, axis=0)


def evaluate_split(bundle, data, idx):
    """Evaluate boundary shape, strain energy, Gauss-Newton stiffness, and interior displacement L2 errors."""
    man_p = bundle["manifold_params"]
    pot_p = bundle["potential_params"]
    fld_p = bundle["field_params"]
    geom = bundle["geom"]

    m = int(geom["modal_dim"])
    phi_m = jnp.asarray(geom["phi_m"], dtype=jnp.float64)
    phi_aux = jnp.asarray(geom["phi_aux"], dtype=jnp.float64)
    outer_xy = jnp.asarray(geom["coordinates"][geom["outer_nodes"]], dtype=jnp.float64)
    ow = np.asarray(geom["outer_weights"], dtype=np.float64)
    norm_w = jnp.asarray(ow / np.sum(ow), dtype=jnp.float64)
    sqrt_norm_w = jnp.sqrt(norm_w)
    inv_sqrt_lam = jnp.asarray(1.0 / np.sqrt(np.asarray(geom["lambda_0"], dtype=np.float64)))

    q_ev = data["q"][idx]
    r_ev = data["r_aux"][idx]
    e_ev = data["energy"][idx]
    u_ev = data["u_full"][idx]
    fq_ev, kq_ev = build_q_targets(man_p, m, q_ev, data["f_160"][idx], data["k_160"][idx])

    q_j = jnp.asarray(q_ev)
    r_pred = np.asarray(jax.jit(jax.vmap(lambda q: predict_r_aux(man_p, q)))(q_j))
    b_rel = float(np.sqrt(np.sum((r_pred - r_ev) ** 2) / max(np.sum(q_ev ** 2) + np.sum(r_ev ** 2), 1e-30)))

    @jax.jit
    def _eval_se(qb):
        return jax.vmap(
            lambda qi: eval_super_element(pot_p, man_p, qi, phi_m, phi_aux, outer_xy, norm_w, sqrt_norm_w)[:4]
        )(qb)

    eps, fps, kgns, ubs = [], [], [], []
    chunk = 16
    pad = (-len(q_ev)) % chunk
    q_pad = jnp.concatenate([q_j, q_j[:pad]], axis=0) if pad > 0 else q_j
    for i0 in range(0, len(q_pad), chunk):
        eb, fb, kb, ubb = _eval_se(q_pad[i0 : i0 + chunk])
        eps.append(np.asarray(eb))
        fps.append(np.asarray(fb))
        kgns.append(np.asarray(kb))
        ubs.append(np.asarray(ubb))

    ep = np.concatenate(eps, axis=0)[: len(q_ev)]
    fp = np.concatenate(fps, axis=0)[: len(q_ev)]
    kgnp = np.concatenate(kgns, axis=0)[: len(q_ev)]
    ub_pred = np.concatenate(ubs, axis=0)[: len(q_ev)]

    e_rel = float(np.sqrt(np.sum((ep - e_ev) ** 2) / max(np.sum(e_ev ** 2), 1e-30)))
    isl = np.asarray(inv_sqrt_lam)
    fh_p, fh_t = fp * isl[None, :], fq_ev * isl[None, :]
    fhat_rel = float(np.sqrt(np.sum((fh_p - fh_t) ** 2) / max(np.sum(fh_t ** 2), 1e-30)))
    kh_p = (isl[None, :, None] * kgnp) * isl[None, None, :]
    kh_t = (isl[None, :, None] * kq_ev) * isl[None, None, :]
    kgn_rel = float(np.sqrt(np.sum((kh_p - kh_t) ** 2) / max(np.sum(kh_t ** 2), 1e-30)))

    @jax.jit
    def _pred_u(fp, ubb):
        return predict_full_field_from_ub(fp, geom, ubb)

    u_preds = []
    for i0 in range(0, len(ub_pred), 64):
        u_preds.append(np.asarray(_pred_u(fld_p, jnp.asarray(ub_pred[i0 : i0 + 64]))))
    u_pred = np.concatenate(u_preds, axis=0)
    u_rel = float(np.sqrt(np.sum((u_pred - u_ev) ** 2) / max(np.sum(u_ev ** 2), 1e-30)))

    return {
        "b_rel": b_rel,
        "e_rel": e_rel,
        "fhat_rel": fhat_rel,
        "kgn_rel": kgn_rel,
        "u_rel": u_rel,
        "u_pred": u_pred,
        "u_true": u_ev,
    }


def plot_ring_preview(geom, u_true_all, u_pred_all, save_path):
    """Plot the most-deformed single-ring Q4 mesh comparison (FEM vs MIKA vs pointwise error)."""
    coords = np.asarray(geom["coordinates"], dtype=np.float64)
    elems = np.asarray(geom["elements"], dtype=np.int32)
    pick = int(np.argmax(np.linalg.norm(u_true_all.reshape(len(u_true_all), -1), axis=1)))

    u_t = u_true_all[pick]
    u_p = u_pred_all[pick]
    def_t = coords + u_t
    def_p = coords + u_p

    mag_t = np.mean(np.linalg.norm(u_t, axis=-1)[elems], axis=1)
    mag_p = np.mean(np.linalg.norm(u_p, axis=-1)[elems], axis=1)
    mag_e = np.mean(np.linalg.norm(u_p - u_t, axis=-1)[elems], axis=1)
    vmax = max(float(mag_t.max()), 1e-6)

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0), dpi=160)
    specs = [
        (def_t, mag_t, "jet", vmax, "FEM Reference Deformed Ring |u| (m)"),
        (def_p, mag_p, "jet", vmax, "MIKA Super-Element + Field |u| (m)"),
        (def_t, mag_e, "magma", max(float(mag_e.max()), 1e-6), "Pointwise Error |u - u_FEM| (m)"),
    ]
    for ax, (xy, val, cmap, vm, title) in zip(axes, specs):
        poly = PolyCollection(xy[elems], array=val, cmap=cmap, edgecolors="none")
        poly.set_clim(0.0, vm)
        ax.add_collection(poly)
        ax.autoscale_view()
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=10)
        ax.axis("off")
        plt.colorbar(poly, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)


###############################################################################
# 3-stage training from scratch
###############################################################################

def train_three_stage_twin(data):
    """Train the boundary manifold decoder, 1D-Ricker J^T J potential, and interior field operator."""
    tr_idx, va_idx = data["tr_idx"], data["va_idx"]
    m, n_aux = data["modal_dim"], data["aux_dim"]
    coordinates = data["coordinates"]
    outer_nodes = data["outer_nodes"]
    interior_nodes = data["interior_nodes"]
    outer_weights = data["outer_weights"]
    lambda_0 = data["lambda_0"]
    phi_m = data["phi_m"]
    phi_aux = data["phi_aux"]
    harmonic_lift = data["harmonic_lift"]
    sym_q_ops = data["d4_q_ops"]
    sym_aux_ops = data["d4_aux_ops"]
    coord_scale = data["coord_scale"]
    disp_scale = data["disp_scale"]

    q_tr_base, q_va = data["q"][tr_idx], data["q"][va_idx]
    raux_tr_base, raux_va = data["r_aux"][tr_idx], data["r_aux"][va_idx]
    e_tr_base, e_va = data["energy"][tr_idx], data["energy"][va_idx]
    ufull_tr_base, ufull_va = data["u_full"][tr_idx], data["u_full"][va_idx]

    n_sym = sym_q_ops.shape[0]
    q_tr = np.einsum("smk,nk->snm", sym_q_ops, q_tr_base).reshape(-1, m)
    raux_tr = np.einsum("sak,nk->sna", sym_aux_ops, raux_tr_base).reshape(-1, n_aux)
    q_rms = float(np.sqrt(np.mean(np.sum(q_tr_base ** 2, axis=1)) / m))
    r_rms = float(np.sqrt(np.mean(np.sum(raux_tr_base ** 2, axis=1)) / n_aux))
    rng = np.random.default_rng(SEED)

    # --- Stage 1: Boundary manifold decoder ---
    print(f"[Stage 1/3] Training boundary manifold decoder ({MANIFOLD_EPOCHS} epochs)...")
    man_init = init_manifold_decoder(SEED + 1, m, n_aux, q_rms=q_rms, r_rms=r_rms)
    mlp_m = man_init["mlp"]
    opt_m = init_adamw(mlp_m)
    raux_floor = float(np.quantile(np.linalg.norm(raux_tr_base, axis=1), 0.25)) + 1.0e-7
    wrap_m = lambda mp: {"mlp": mp, "q_rms": man_init["q_rms"], "r_rms": man_init["r_rms"]}

    @jax.jit
    def step_s1(mp, opt_st, qb, rb, lr):
        def _loss(p):
            pred = jax.vmap(lambda q: predict_r_aux(wrap_m(p), q))(qb)
            diff = pred - rb
            mse = jnp.mean(jnp.sum(diff ** 2, axis=1)) / (n_aux * (r_rms ** 2))
            rel = jnp.mean(jnp.sum(diff ** 2, axis=1) / ((jnp.linalg.norm(rb, axis=1) + raux_floor) ** 2))
            return mse + 0.5 * rel

        lv, grads = jax.value_and_grad(_loss)(mp)
        mp_n, opt_n = adamw_update(mp, grads, opt_st, lr)
        return mp_n, opt_n, lv

    q_va_j, raux_va_j = jnp.asarray(q_va), jnp.asarray(raux_va)
    tot_s1 = MANIFOLD_EPOCHS * math.ceil(len(q_tr) / 256)
    best_mlp_m, best_b_rel, g_step = mlp_m, 1.0e9, 0
    for ep in range(1, MANIFOLD_EPOCHS + 1):
        perm = rng.permutation(len(q_tr))
        for b0 in range(0, len(q_tr), 256):
            ids = perm[b0 : b0 + 256]
            lr = cosine_lr(g_step, tot_s1, lr_max=1.8e-3)
            mlp_m, opt_m, _ = step_s1(mlp_m, opt_m, jnp.asarray(q_tr[ids]), jnp.asarray(raux_tr[ids]), jnp.asarray(lr))
            g_step += 1
        if ep % 50 == 0 or ep == MANIFOLD_EPOCHS:
            pred_v = jax.vmap(lambda q: predict_r_aux(wrap_m(mlp_m), q))(q_va_j)
            br = float(jnp.sqrt(jnp.sum((pred_v - raux_va_j) ** 2) / (jnp.sum(q_va_j ** 2) + jnp.sum(raux_va_j ** 2))))
            if br < best_b_rel:
                best_b_rel, best_mlp_m = br, mlp_m
            print(f"  Stage 1 Epoch {ep:3d}/{MANIFOLD_EPOCHS} | Best Boundary Shape L2: {100 * best_b_rel:.4f}%")
    manifold_params = wrap_m(best_mlp_m)

    # --- Stage 2: 1D-Ricker MIKA J^T J boundary energy super-element ---
    fq_tr_base, kq_tr_base = build_q_targets(manifold_params, m, q_tr_base, data["f_160"][tr_idx], data["k_160"][tr_idx])
    fq_va, kq_va = build_q_targets(manifold_params, m, q_va, data["f_160"][va_idx], data["k_160"][va_idx])

    outer_xy_np = coordinates[outer_nodes]
    outer_xy_j = jnp.asarray(outer_xy_np)
    edge_scale = float(np.mean(np.linalg.norm(np.roll(outer_xy_np, -1, axis=0) - outer_xy_np, axis=1)))
    norm_quad_w_j = jnp.asarray(outer_weights / np.sum(outer_weights))
    sqrt_norm_quad_w_j = jnp.sqrt(norm_quad_w_j)
    phi_m_j, phi_aux_j = jnp.asarray(phi_m), jnp.asarray(phi_aux)
    inv_sqrt_lam = 1.0 / np.sqrt(lambda_0)
    inv_sqrt_lam_j = jnp.asarray(inv_sqrt_lam)

    ub_tr_sample = np.asarray(jax.jit(jax.vmap(lambda q: decode_boundary_u(manifold_params, q, phi_m_j, phi_aux_j)))(jnp.asarray(q_tr_base)))
    u_b_scale = float(np.sqrt(np.mean(ub_tr_sample ** 2)))
    du_scale = float(np.sqrt(np.mean((np.roll(ub_tr_sample, -1, axis=1) - np.roll(ub_tr_sample, 1, axis=1)) ** 2)))
    d2u_scale = float(np.sqrt(np.mean((np.roll(ub_tr_sample, -1, axis=1) - 2.0 * ub_tr_sample + np.roll(ub_tr_sample, 1, axis=1)) ** 2)))
    e_scale = float(np.median(e_tr_base))

    print(f"[Stage 2/3] Training 1D-Ricker MIKA J^T J potential ({POTENTIAL_EPOCHS} epochs)...")
    pot_init = init_potential_network(SEED + 2, coord_scale, edge_scale, u_b_scale, du_scale, d2u_scale, e_scale, lambda_0)
    t_keys = ("coord_mlp", "value_mlp", "readout_mlp", "kernel_width_logit")
    pot_train = {k: pot_init[k] for k in t_keys}
    pot_static = {k: pot_init[k] for k in pot_init if k not in t_keys}
    opt_p = init_adamw(pot_train)
    merge_pot = lambda pt: {**pt, **pot_static}

    e_floor = float(np.quantile(e_tr_base, 0.20)) + 1.0e-7
    fhat_floor = float(np.quantile(np.linalg.norm(fq_tr_base * inv_sqrt_lam[None, :], axis=1), 0.20)) + 1.0e-7
    fbend_floor = float(np.quantile(np.linalg.norm(fq_tr_base[:, :24], axis=1), 0.20)) + 1.0e-7

    man_mlp_frz = manifold_params["mlp"]
    inv_q_rms_frz = jnp.broadcast_to(1.0 / manifold_params["q_rms"], (m,))
    man_val0, man_j0 = apply_mlp_and_jac_1d(man_mlp_frz, jnp.zeros((m,), dtype=jnp.float64))
    phi_aux_r = phi_aux_j * manifold_params["r_rms"]
    phi_eff = phi_m_j - phi_aux_r @ (man_j0 * inv_q_rms_frz[None, :])
    ub_bias0 = -(phi_aux_r @ man_val0)

    def _decode_ub_jub(qi):
        out, jac = apply_mlp_and_jac_1d(man_mlp_frz, qi * inv_q_rms_frz)
        return (phi_eff @ qi + phi_aux_r @ out + ub_bias0).reshape(192, 2), phi_eff + phi_aux_r @ (jac * inv_q_rms_frz[None, :])

    def _mlp_pre0(mlp, a0):
        h = jax.nn.silu(a0)
        for blk in mlp["blocks"]:
            h = h + jax.nn.silu(h @ blk["w"] + blk["b"])
        return h @ mlp["out_w"] + mlp["out_b"]

    xm1, xp1 = jnp.roll(outer_xy_j, 1, axis=0), jnp.roll(outer_xy_j, -1, axis=0)
    x_sten = jnp.concatenate([outer_xy_j / coord_scale, (xp1 - xm1) / (2.0 * edge_scale), (xp1 - 2.0 * outer_xy_j + xm1) / edge_scale], axis=-1)
    coord_in0 = jnp.concatenate([x_sten, x_sten], axis=-1)
    val_in0 = jnp.concatenate([x_sten, x_sten, jnp.zeros_like(x_sten)], axis=-1)
    sc_x6 = jnp.asarray([1.0 / coord_scale, 1.0 / coord_scale, 0.5 / edge_scale, 0.5 / edge_scale, 1.0 / edge_scale, 1.0 / edge_scale], dtype=jnp.float64)
    sc_u6 = jnp.asarray([1.0 / u_b_scale, 1.0 / u_b_scale, 1.0 / du_scale, 1.0 / du_scale, 1.0 / d2u_scale, 1.0 / d2u_scale], dtype=jnp.float64)
    z_r0 = jnp.zeros((2 * POTENTIAL_HEADS,), dtype=jnp.float64)
    f1d, sw1d, r_out_sc, c_fl = pot_static["freqs_1d"], pot_static["sqrt_w_1d"], pot_static["r_out_scale"], pot_static["floor_stiff"]

    @jax.jit
    def step_s2(pt, opt_st, qb, eb, fqb, kqb, probes_hat, lr):
        probes_q = probes_hat * inv_sqrt_lam_j[None, :, None]
        ub_b, jub_b = jax.vmap(_decode_ub_jub)(qb)
        probes_u = jnp.einsum("bsm,bmp->bsp", jub_b, probes_q).reshape(qb.shape[0], 192, 2, probes_q.shape[-1])
        k_true_v = jnp.einsum("bij,bjk->bik", kqb, probes_q)

        def _loss(p):
            cm, vm, rm = p["coord_mlp"], p["value_mlp"], p["readout_mlp"]
            ca0, cuw = coord_in0 @ cm["in_w"] + cm["in_b"], sc_x6[:, None] * cm["in_w"][6:, :]
            va0 = val_in0 @ vm["in_w"] + vm["in_b"]
            vuw = sc_x6[:, None] * vm["in_w"][6:12, :] + sc_u6[:, None] * vm["in_w"][12:, :]
            vz0, rz0 = apply_smooth_mlp(vm, val_in0), apply_smooth_mlp(rm, z_r0)
            kw = 0.12 + (2.20 - 0.12) * jax.nn.sigmoid(p["kernel_width_logit"])

            def _r_ub(u_b):
                um1, up1 = jnp.roll(u_b, 1, axis=0), jnp.roll(u_b, -1, axis=0)
                u6 = jnp.concatenate([u_b, up1 - um1, up1 - 2.0 * u_b + um1], axis=-1)
                phi = _mlp_pre0(cm, ca0 + u6 @ cuw)
                pm = jnp.sum(norm_quad_w_j[:, None] * phi, axis=0)
                pv = jnp.sum(norm_quad_w_j[:, None] * ((phi - pm[None, :]) ** 2), axis=0)
                ph = ((phi - pm[None, :]) / (kw * jnp.sqrt(pv + 1.0e-6))[None, :])[:, :, None] * f1d[None, None, :]
                pc, ps = jnp.cos(ph) * sw1d[None, None, :], jnp.sin(ph) * sw1d[None, None, :]
                vf = _mlp_pre0(vm, va0 + u6 @ vuw) - vz0
                vw = vf * norm_quad_w_j[:, None]
                cc, cs_c = jnp.einsum("shr,sh->hr", pc, vw), jnp.einsum("shr,sh->hr", ps, vw)
                agg = jnp.concatenate([vf, jnp.einsum("shr,hr->sh", pc, cc) + jnp.einsum("shr,hr->sh", ps, cs_c)], axis=-1)
                return (r_out_sc * (sqrt_norm_quad_w_j[:, None] * (apply_smooth_mlp(rm, agg) - rz0))).reshape(-1)

            def _hvp(qi, ui, jui, prui):
                rv, vjp_u = jax.vjp(_r_ub, ui)
                jrt_r = jui.T @ vjp_u(rv)[0].reshape(384)
                jrt_jr_v = jax.vmap(lambda vu: jui.T @ vjp_u(jax.jvp(_r_ub, (ui,), (vu,))[1])[0].reshape(384), in_axes=-1, out_axes=1)(prui)
                return 0.5 * jnp.sum(rv ** 2) + 0.5 * jnp.sum(c_fl * (qi ** 2)), jrt_r + c_fl * qi, jrt_jr_v

            e_p, fq_p, jrt_jr_v = jax.vmap(_hvp)(qb, ub_b, jub_b, probes_u)
            kgn_v = jrt_jr_v + c_fl[None, :, None] * probes_q
            l_e = jnp.mean(((e_p - eb) / (eb + e_floor)) ** 2)
            fhp, fht = fq_p * inv_sqrt_lam_j[None, :], fqb * inv_sqrt_lam_j[None, :]
            l_fh = jnp.mean(jnp.sum((fhp - fht) ** 2, axis=1) / ((jnp.linalg.norm(fht, axis=1) + fhat_floor) ** 2))
            l_fb = jnp.mean(jnp.sum((fq_p[:, :24] - fqb[:, :24]) ** 2, axis=1) / ((jnp.linalg.norm(fqb[:, :24], axis=1) + fbend_floor) ** 2))
            hvp_p, hvp_t = kgn_v * inv_sqrt_lam_j[None, :, None], k_true_v * inv_sqrt_lam_j[None, :, None]
            l_k = jnp.mean(jnp.sum((hvp_p - hvp_t) ** 2, axis=(1, 2)) / (jnp.sum(hvp_t ** 2, axis=(1, 2)) + 0.15))
            return 2.0 * l_e + 2.5 * l_fh + 2.5 * l_fb + 1.0 * l_k

        lv, grads = jax.value_and_grad(_loss)(pt)
        pt_n, opt_n = adamw_update(pt, grads, opt_st, lr)
        return pt_n, opt_n, lv

    q_base_j, e_base_j, fq_base_j, kq_base_j, sym_q_j = (
        jnp.asarray(q_tr_base), jnp.asarray(e_tr_base), jnp.asarray(fq_tr_base), jnp.asarray(kq_tr_base), jnp.asarray(sym_q_ops)
    )
    n_base = len(q_tr_base)
    steps_s2 = math.ceil(n_base / 64)
    tot_s2 = POTENTIAL_EPOCHS * steps_s2

    @jax.jit
    def run_ep_s2(pt, opt_st, key_ep, ep_idx):
        kp, ks, kpr = jax.random.split(key_ep, 3)
        perm = jax.random.permutation(kp, n_base)
        pad_n = steps_s2 * 64 - n_base
        perm_pad = jnp.concatenate([perm, perm[:pad_n]], axis=0).reshape(steps_s2, 64)
        s_ids = jax.random.randint(ks, (steps_s2, 64), 0, n_sym)
        p_keys = jax.random.split(kpr, steps_s2)

        def _body(carry, inp):
            pc, oc, stp = carry
            b_i, s_i, pk = inp
            ops = sym_q_j[s_i]
            qb = jnp.einsum("bmi,bi->bm", ops, q_base_j[b_i])
            fqb = jnp.einsum("bmi,bi->bm", ops, fq_base_j[b_i])
            kqb = jnp.einsum("bmi,bij,bnj->bmn", ops, kq_base_j[b_i], ops)
            pr = jax.random.normal(pk, (64, m, 4), dtype=jnp.float64)
            pr = pr / jnp.maximum(jnp.linalg.norm(pr, axis=1, keepdims=True), 1.0e-12)
            prog = jnp.clip(stp / jnp.maximum(tot_s2 - 1, 1), 0.0, 1.0)
            lr_v = LEARNING_RATE * (0.02 + 0.98 * 0.5 * (1.0 + jnp.cos(jnp.pi * prog)))
            pn, on, lv = step_s2(pc, oc, qb, e_base_j[b_i], fqb, kqb, pr, lr_v)
            return (pn, on, stp + 1), lv

        (pt_o, opt_o, _), _ = jax.lax.scan(_body, (pt, opt_st, (ep_idx - 1) * steps_s2), (perm_pad, s_ids, p_keys))
        return pt_o, opt_o

    key_pr = jax.random.PRNGKey(SEED + 99)
    best_pot_train, best_e_rel = pot_train, 1.0e9
    for ep in range(1, POTENTIAL_EPOCHS + 1):
        key_pr, sub_ep = jax.random.split(key_pr)
        pot_train, opt_p = run_ep_s2(pot_train, opt_p, sub_ep, jnp.asarray(ep, dtype=jnp.int32))
        if ep % 100 == 0 or ep == POTENTIAL_EPOCHS:
            ep_preds = np.asarray(
                jax.jit(jax.vmap(lambda qi: eval_super_element(merge_pot(pot_train), manifold_params, qi, phi_m_j, phi_aux_j, outer_xy_j, norm_quad_w_j, sqrt_norm_quad_w_j)[0]))(q_va_j)
            )
            er = float(np.sqrt(np.sum((ep_preds - e_va) ** 2) / np.sum(e_va ** 2)))
            if er < best_e_rel:
                best_e_rel, best_pot_train = er, pot_train
            print(f"  Stage 2 Epoch {ep:3d}/{POTENTIAL_EPOCHS} | Val Strain Energy L2: {100 * er:.2f}% | Best: {100 * best_e_rel:.2f}%")
    potential_params = merge_pot(best_pot_train)

    # --- Stage 3: 64-head R16 interior displacement field operator ---
    print(f"[Stage 3/3] Training 64-head R16 interior MIKA field operator ({FIELD_EPOCHS} epochs)...")
    field_params = init_field_decoder(SEED + 3, heads=FIELD_HEADS, width=FIELD_WIDTH, blocks=FIELD_BLOCKS)
    opt_f = init_adamw(field_params)
    geom_dict = {
        "modal_dim": np.asarray(m, dtype=np.int64),
        "aux_dim": np.asarray(n_aux, dtype=np.int64),
        "lambda_0": lambda_0,
        "phi_m": phi_m,
        "phi_aux": phi_aux,
        "harmonic_lift": harmonic_lift,
        "coordinates": coordinates,
        "elements": data["elements"],
        "outer_nodes": outer_nodes,
        "interior_nodes": interior_nodes,
        "outer_weights": outer_weights,
        "coord_scale": np.asarray(coord_scale, dtype=np.float64),
        "disp_scale": np.asarray(disp_scale, dtype=np.float64),
    }

    ub_tr_pred = np.asarray(jax.jit(jax.vmap(lambda q: decode_boundary_u(manifold_params, q, phi_m_j, phi_aux_j)))(q_base_j))
    ub_va_pred = jax.jit(jax.vmap(lambda q: decode_boundary_u(manifold_params, q, phi_m_j, phi_aux_j)))(q_va_j)
    ufull_va_j = jnp.asarray(ufull_va)
    u_floor = float(np.quantile(np.linalg.norm(ufull_tr_base.reshape(len(ufull_tr_base), -1), axis=1), 0.15)) + 1.0e-7

    @jax.jit
    def step_s3(fp, opt_st, ubb, utarg, lr):
        def _loss(p):
            up = predict_full_field_from_ub(p, geom_dict, ubb)
            diff = (up - utarg).reshape(ubb.shape[0], -1)
            tn = jnp.linalg.norm(utarg.reshape(ubb.shape[0], -1), axis=1)
            return jnp.mean(jnp.sum(diff ** 2, axis=1) / ((tn + u_floor) ** 2)) + 0.5 * jnp.mean(diff ** 2) / (disp_scale ** 2)

        lv, grads = jax.value_and_grad(_loss)(fp)
        fp_n, opt_n = adamw_update(fp, grads, opt_st, lr)
        return fp_n, opt_n, lv

    @jax.jit
    def eval_s3(fp, ubb, utarg):
        up = predict_full_field_from_ub(fp, geom_dict, ubb)
        return jnp.sqrt(jnp.sum((up - utarg) ** 2) / jnp.maximum(jnp.sum(utarg ** 2), 1.0e-30))

    tot_s3 = FIELD_EPOCHS * math.ceil(len(ub_tr_pred) / 64)
    best_field_params, best_u_rel, g_step = field_params, float(eval_s3(field_params, ub_va_pred, ufull_va_j)), 0
    for ep in range(1, FIELD_EPOCHS + 1):
        perm = rng.permutation(len(ub_tr_pred))
        for b0 in range(0, len(ub_tr_pred), 64):
            ids = perm[b0 : b0 + 64]
            lr = cosine_lr(g_step, tot_s3, lr_max=6.5e-4)
            field_params, opt_f, _ = step_s3(
                field_params, opt_f, jnp.asarray(ub_tr_pred[ids]), jnp.asarray(ufull_tr_base[ids]), jnp.asarray(lr)
            )
            g_step += 1
        if ep % 100 == 0 or ep == FIELD_EPOCHS:
            ur = float(eval_s3(field_params, ub_va_pred, ufull_va_j))
            if ur < best_u_rel:
                best_u_rel, best_field_params = ur, field_params
            print(f"  Stage 3 Epoch {ep:3d}/{FIELD_EPOCHS} | Best Full-Field Displacement L2: {100 * best_u_rel:.2f}%")

    return {
        "manifold_params": manifold_params,
        "potential_params": potential_params,
        "field_params": best_field_params,
        "geom": geom_dict,
    }


###############################################################################
# Main training and evaluation flow
###############################################################################

def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    data = load_dataset(DATA_PATH)

    if RUN_TRAINING:
        TRAINED_CKPT_DIR.mkdir(exist_ok=True)
        bundle = train_three_stage_twin(data)
        save_checkpoint(TRAINED_CKPT_DIR / "best_model.npz", bundle)
        print(f"Saved trained digital-twin checkpoint to {TRAINED_CKPT_DIR / 'best_model.npz'}")
    else:
        if not PRETRAINED_CKPT.is_file():
            print(f"Missing pretrained checkpoint: {PRETRAINED_CKPT}")
            print("Please download Hyperelastic_Contact_2D.npz into Checkpoints/JAX/ or set RUN_TRAINING = True.")
            sys.exit(1)
        bundle = load_checkpoint(PRETRAINED_CKPT)
        print(f"2D Hyperelastic Annulus MIKA Super-Element Twin | Parameters: {parameter_count(bundle):,}")
        print(f"Loaded pretrained checkpoint: {PRETRAINED_CKPT.name}")

    val_m = evaluate_split(bundle, data, data["va_idx"])
    test_m = evaluate_split(bundle, data, data["te_idx"])

    print(
        f"Validation | Boundary Shape L2: {val_m['b_rel'] * 100:.3f}% | Energy L2: {val_m['e_rel'] * 100:.2f}% | "
        f"GN Stiffness L2: {val_m['kgn_rel'] * 100:.2f}% | Interior Field u L2: {val_m['u_rel'] * 100:.2f}%"
    )
    print(
        f"Test       | Boundary Shape L2: {test_m['b_rel'] * 100:.3f}% | Energy L2: {test_m['e_rel'] * 100:.2f}% | "
        f"GN Stiffness L2: {test_m['kgn_rel'] * 100:.2f}% | Interior Field u L2: {test_m['u_rel'] * 100:.2f}%"
    )

    fig_path = OUTPUT_DIR / "prediction_preview.png"
    plot_ring_preview(bundle["geom"], test_m["u_true"], test_m["u_pred"], fig_path)
    print(f"Saved single-ring prediction preview to {fig_path}")


if __name__ == "__main__":
    main()
