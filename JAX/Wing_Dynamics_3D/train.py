# Authors: Haolin Li, Chuanjie Cui, Yuyang Miao, Jinshuai Bai, Yuantong Gu, Weiqiu Chen
# Date: 2026-12-10
# Description: Train and evaluate the 3D wing-box shell causal spatiotemporal MIKA operator.

from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda x, **kwargs: x

TASK_ROOT = Path(__file__).resolve().parent
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from model import forward, init_model, load_checkpoint, parameter_count, save_checkpoint

###############################################################################
# Configuration
###############################################################################

REPO_ROOT = TASK_ROOT.parents[1]
DATA_PATH = REPO_ROOT / "Datasets" / "Wing_Dynamics_3D.npz"
PRETRAINED_CKPT = REPO_ROOT / "Checkpoints" / "JAX" / "Wing_Dynamics_3D.npz"

# Set RUN_TRAINING = False to evaluate the pretrained checkpoint directly,
# or RUN_TRAINING = True to train a new model from scratch.
RUN_TRAINING = False

EPOCHS = 200
BATCH_SIZE = 4
LEARNING_RATE = 5e-4
WARMUP_EPOCHS = 5
SEED = 20261201

OUTPUT_DIR = TASK_ROOT / "outputs"
TRAINED_CKPT_DIR = TASK_ROOT / "checkpoints_trained"


###############################################################################
# Dataset loading
###############################################################################

def load_dataset(data_path):
    """Load the 3D wing-box unsteady aerodynamic pressure, displacement, and shell strain dataset."""
    if not data_path.is_file():
        print(f"Missing dataset: {data_path}")
        print("Please download Wing_Dynamics_3D.npz and place it in the Datasets/ folder.")
        sys.exit(1)

    d = np.load(data_path, allow_pickle=False)
    geom = {
        "nodes": d["nodes"].astype(np.float32),
        "quads": d["quads"].astype(np.int32),
        "nodes_norm": d["nodes_norm"].astype(np.float32),
        "quad_centroids_norm": d["quad_centroids_norm"].astype(np.float32),
        "skin_centroids_norm": d["skin_centroids_norm"].astype(np.float32),
        "skin_unit_normal": d["skin_unit_normal"].astype(np.float32),
        "skin_area_weights": d["skin_area_weights"].astype(np.float32),
        "quad_E0": d["quad_E0"].astype(np.float32),
        "quad_static_cond": d["quad_static_cond"].astype(np.float32),
        "dnorm_dphys": d["dnorm_dphys"].astype(np.float32),
        "t_grid_default_s": d["t_grid_default_s"].astype(np.float32),
        "pressure_scale_Pa": float(d["pressure_scale_Pa"]),
        "u_isotropic_scale_m": float(d["u_isotropic_scale_m"]),
        "eps4_channel_scales": d["eps4_channel_scales"].astype(np.float32),
        "u_case_rms_floor_m": float(d["u_case_rms_floor_m"]),
        "eps_eq_case_rms_floor": float(d["eps_eq_case_rms_floor"]),
    }
    return d, geom


###############################################################################
# Warmup + cosine Adam optimizer
###############################################################################

def schedule_lr(step, total_steps, lr_init, warmup_steps):
    """Linear warmup followed by cosine decay to 5% of lr_init."""
    s = jnp.asarray(step, dtype=jnp.float32)
    tot = float(max(total_steps - 1, 1))
    warm = lr_init * ((s + 1.0) / max(float(warmup_steps), 1.0))
    prog = jnp.clip((s - warmup_steps) / max(tot - warmup_steps, 1.0), 0.0, 1.0)
    cos_v = lr_init * (0.05 + 0.95 * 0.5 * (1.0 + jnp.cos(jnp.pi * prog)))
    return jnp.where(s < warmup_steps, warm, cos_v)


def adam_update(params, grads, m, v, step, lr, clip_norm=1.0):
    """Clipped Adam parameter update."""
    gnorm = jnp.sqrt(sum(jnp.sum(g * g) for g in jax.tree_util.tree_leaves(grads)) + 1e-30)
    scale = jnp.minimum(1.0, clip_norm / (gnorm + 1e-12))
    grads = jax.tree_util.tree_map(lambda g: g * scale, grads)

    b1, b2 = 0.9, 0.999
    t = step + 1.0
    m = jax.tree_util.tree_map(lambda m0, g: b1 * m0 + (1.0 - b1) * g, m, grads)
    v = jax.tree_util.tree_map(lambda v0, g: b2 * v0 + (1.0 - b2) * (g * g), v, grads)
    m_hat = jax.tree_util.tree_map(lambda x: x / (1.0 - b1 ** t), m)
    v_hat = jax.tree_util.tree_map(lambda x: x / (1.0 - b2 ** t), v)
    params = jax.tree_util.tree_map(lambda p, mh, vh: p - lr * mh / (jnp.sqrt(vh) + 1e-8), params, m_hat, v_hat)
    return params, m, v


###############################################################################
# Evaluation, temporal causality check, and visualization
###############################################################################

def build_predict_fn(geom):
    """Compile a JIT-accelerated full-trajectory predictor on the fixed wing geometry."""
    skin_xy = jnp.asarray(geom["skin_centroids_norm"])
    skin_n = jnp.asarray(geom["skin_unit_normal"])
    skin_w = jnp.asarray(geom["skin_area_weights"])
    t_grid = jnp.asarray(geom["t_grid_default_s"])
    nodes_n = jnp.asarray(geom["nodes_norm"])
    quad_n = jnp.asarray(geom["quad_centroids_norm"])
    quad_e0 = jnp.asarray(geom["quad_E0"])
    quad_cond = jnp.asarray(geom["quad_static_cond"])
    dnorm = jnp.asarray(geom["dnorm_dphys"])

    @jax.jit
    def _pred(params, p_norm):
        return forward(params, p_norm, skin_xy, skin_n, skin_w, t_grid, nodes_n, quad_n, quad_e0, quad_cond, dnorm)

    return _pred


def evaluate_split(params, archive, geom, pred_fn, split_name="val"):
    """Evaluate physical-unit displacement and equivalent shell strain global relative L2 on a trajectory split."""
    split_p = archive[f"{split_name}_p_skin_Pa"]
    split_u = archive[f"{split_name}_u_m"]
    split_eps = archive[f"{split_name}_eps4"]

    p_scale = float(geom["pressure_scale_Pa"])
    u_scale = float(geom["u_isotropic_scale_m"])
    eps_scales = geom["eps4_channel_scales"]

    u_err_sq, u_ref_sq = 0.0, 0.0
    eq_err_sq, eq_ref_sq = 0.0, 0.0
    sample_u_pred = None

    for start in range(0, len(split_p), 4):
        stop = min(len(split_p), start + 4)
        p_norm = jnp.asarray(split_p[start:stop], dtype=jnp.float32) / p_scale
        u_n, e_n = pred_fn(params, p_norm)
        u_pred = np.asarray(u_n, dtype=np.float64) * u_scale
        e_pred = np.asarray(e_n, dtype=np.float64) * eps_scales[None, None, None, :]

        if start == 0:
            sample_u_pred = u_pred[0].astype(np.float32)

        u_true = split_u[start:stop].astype(np.float64)
        e_true = split_eps[start:stop].astype(np.float64)

        u_err_sq += float(np.sum((u_pred - u_true) ** 2))
        u_ref_sq += float(np.sum(u_true ** 2))
        eq_err_sq += float(np.sum((e_pred[..., 3] - e_true[..., 3]) ** 2))
        eq_ref_sq += float(np.sum(e_true[..., 3] ** 2))

    # Strict temporal causality audit: perturb aerodynamic pressure strictly for t >= 0.80 s
    p0 = split_p[:1].astype(np.float32) / p_scale
    t_s = geom["t_grid_default_s"]
    dp = np.zeros_like(p0)
    dp[:, t_s >= 0.80, :] = 0.5
    u_base, _ = pred_fn(params, jnp.asarray(p0))
    u_pert, _ = pred_fn(params, jnp.asarray(p0 + dp))
    pre_pulse_diff = float(np.max(np.abs(np.asarray(u_pert - u_base)[:, t_s < 0.80])))

    u_rel_l2 = float(np.sqrt(u_err_sq / max(u_ref_sq, 1e-30)))
    eq_rel_l2 = float(np.sqrt(eq_err_sq / max(eq_ref_sq, 1e-30)))
    return u_rel_l2, eq_rel_l2, pre_pulse_diff, sample_u_pred


def plot_wing_preview(archive, geom, sample_u_pred, save_path):
    """Plot peak-deflection 3D wing field and wingtip vertical displacement time history."""
    nodes = geom["nodes"]
    t_s = geom["t_grid_default_s"]
    u_true_traj = archive["val_u_m"][0]
    tip_node = int(np.argmax(nodes[:, 1]))
    peak_t = int(np.argmax(np.abs(u_true_traj[:, tip_node, 2])))

    u_true_pk = u_true_traj[peak_t]
    u_pred_pk = sample_u_pred[peak_t]
    mag_true = np.linalg.norm(u_true_pk, axis=-1)
    mag_pred = np.linalg.norm(u_pred_pk, axis=-1)
    vmax = max(float(mag_true.max()), 1e-6)

    fig = plt.figure(figsize=(13.5, 4.2), dpi=160)
    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    sc1 = ax1.scatter(nodes[:, 0], nodes[:, 1], nodes[:, 2] + u_true_pk[:, 2], c=mag_true, s=2, cmap="jet", vmin=0.0, vmax=vmax)
    ax1.set_title("FEM Peak Wing Deflection |u| (m)", fontsize=10)
    ax1.set_axis_off()
    plt.colorbar(sc1, ax=ax1, fraction=0.035, pad=0.02)

    ax2 = fig.add_subplot(1, 3, 2, projection="3d")
    sc2 = ax2.scatter(nodes[:, 0], nodes[:, 1], nodes[:, 2] + u_pred_pk[:, 2], c=mag_pred, s=2, cmap="jet", vmin=0.0, vmax=vmax)
    ax2.set_title("MIKA Peak Wing Deflection |u| (m)", fontsize=10)
    ax2.set_axis_off()
    plt.colorbar(sc2, ax=ax2, fraction=0.035, pad=0.02)

    ax3 = fig.add_subplot(1, 3, 3)
    ax3.plot(t_s, u_true_traj[:, tip_node, 2], "k-", lw=1.8, label="FEM Reference")
    ax3.plot(t_s, sample_u_pred[:, tip_node, 2], "r--", lw=1.5, label="MIKA Prediction")
    ax3.set_xlabel("Time t (s)")
    ax3.set_ylabel("Wingtip Vertical Displacement u_z (m)")
    ax3.set_title("Wingtip Time History", fontsize=10)
    ax3.legend(frameon=False)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)


###############################################################################
# Main training and evaluation flow
###############################################################################

def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    archive, geom = load_dataset(DATA_PATH)
    params = init_model(seed=SEED)
    pred_fn = build_predict_fn(geom)
    print(f"3D Wing-Box Shell Causal Spatiotemporal MIKA | Parameters: {parameter_count(params):,}")

    if RUN_TRAINING:
        TRAINED_CKPT_DIR.mkdir(exist_ok=True)
        tr_p = archive["train_p_skin_Pa"]
        tr_u = archive["train_u_m"]
        tr_e = archive["train_eps4"]
        n_train = len(tr_p)
        steps_per_epoch = int(np.ceil(n_train / BATCH_SIZE))
        total_steps = EPOCHS * steps_per_epoch
        warmup_steps = WARMUP_EPOCHS * steps_per_epoch

        p_scale = float(geom["pressure_scale_Pa"])
        u_scale = float(geom["u_isotropic_scale_m"])
        e_scales = jnp.asarray(geom["eps4_channel_scales"])[None, None, None, :]
        u_fl_sq = (float(geom["u_case_rms_floor_m"]) / u_scale) ** 2
        e_fl_sq = (float(geom["eps_eq_case_rms_floor"]) / float(geom["eps4_channel_scales"][3])) ** 2

        skin_xy = jnp.asarray(geom["skin_centroids_norm"])
        skin_n = jnp.asarray(geom["skin_unit_normal"])
        skin_w = jnp.asarray(geom["skin_area_weights"])
        t_grid = jnp.asarray(geom["t_grid_default_s"])
        nodes_n = jnp.asarray(geom["nodes_norm"])
        quad_n = jnp.asarray(geom["quad_centroids_norm"])
        quad_e0 = jnp.asarray(geom["quad_E0"])
        quad_cond = jnp.asarray(geom["quad_static_cond"])
        dnorm = jnp.asarray(geom["dnorm_dphys"])

        m = jax.tree_util.tree_map(jnp.zeros_like, params)
        v = jax.tree_util.tree_map(jnp.zeros_like, params)

        def loss_fn(p, b_pn, b_un, b_en):
            up, ep = forward(p, b_pn, skin_xy, skin_n, skin_w, t_grid, nodes_n, quad_n, quad_e0, quad_cond, dnorm)
            du_sq = jnp.mean((up - b_un) ** 2, axis=(1, 2, 3))
            tu_sq = jnp.mean(b_un ** 2, axis=(1, 2, 3))
            loss_u = 0.5 * jnp.mean(du_sq) + 0.5 * jnp.mean(du_sq / (tu_sq + u_fl_sq))

            de_sq = jnp.mean((ep - b_en) ** 2, axis=(1, 2, 3))
            te_sq = jnp.mean(b_en ** 2, axis=(1, 2, 3))
            loss_e = 0.5 * jnp.mean(de_sq) + 0.5 * jnp.mean(de_sq / (te_sq + e_fl_sq))
            return loss_u + 0.5 * loss_e

        @jax.jit
        def train_step(p, m_st, v_st, step_idx, b_pn, b_un, b_en):
            lv, grads = jax.value_and_grad(loss_fn)(p, b_pn, b_un, b_en)
            lr = schedule_lr(step_idx, total_steps, LEARNING_RATE, warmup_steps)
            p, m_st, v_st = adam_update(p, grads, m_st, v_st, step_idx, lr)
            return p, m_st, v_st, lv

        rng = np.random.default_rng(SEED)
        step = 0
        best_val = float("inf")
        best_params = params

        print(f"Start training for {EPOCHS} epochs...")
        for epoch in range(1, EPOCHS + 1):
            order = rng.permutation(n_train)
            pbar = tqdm(range(0, n_train, BATCH_SIZE), desc=f"Epoch {epoch}/{EPOCHS}", leave=False)
            losses = []
            for start in pbar:
                ids = order[start : start + BATCH_SIZE]
                params, m, v, lv = train_step(
                    params,
                    m,
                    v,
                    jnp.asarray(step, dtype=jnp.float32),
                    jnp.asarray(tr_p[ids], dtype=jnp.float32) / p_scale,
                    jnp.asarray(tr_u[ids], dtype=jnp.float32) / u_scale,
                    jnp.asarray(tr_e[ids], dtype=jnp.float32) / e_scales,
                )
                step += 1
                losses.append(float(lv))

            if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS:
                u_l2, eq_l2, _, _ = evaluate_split(params, archive, geom, pred_fn, split_name="val")
                if u_l2 < best_val:
                    best_val = u_l2
                    best_params = params
                    save_checkpoint(TRAINED_CKPT_DIR / "best_model.npz", best_params)
                print(
                    f"Epoch {epoch:3d}/{EPOCHS} | Train Loss: {np.mean(losses):.6f} | "
                    f"Val u Global L2: {u_l2 * 100:.2f}% | Val eps_eq L2: {eq_l2 * 100:.2f}% | Best: {best_val * 100:.2f}%"
                )

        params = best_params
    else:
        if not PRETRAINED_CKPT.is_file():
            print(f"Missing pretrained checkpoint: {PRETRAINED_CKPT}")
            print("Please download Wing_Dynamics_3D.npz into Checkpoints/JAX/ or set RUN_TRAINING = True.")
            sys.exit(1)
        params = load_checkpoint(PRETRAINED_CKPT, params)
        print(f"Loaded pretrained checkpoint: {PRETRAINED_CKPT.name}")

    val_u, val_eq, pre_pulse_diff, sample_u_pred = evaluate_split(params, archive, geom, pred_fn, split_name="val")
    print(f"Validation | Displacement Global L2: {val_u * 100:.3f}% | Equivalent Strain Global L2: {val_eq * 100:.3f}%")
    if "test_p_skin_Pa" in archive.files:
        te_u, te_eq, _, _ = evaluate_split(params, archive, geom, pred_fn, split_name="test")
        print(f"Test       | Displacement Global L2: {te_u * 100:.3f}% | Equivalent Strain Global L2: {te_eq * 100:.3f}%")
    print(f"Strict Causality Pre-Pulse Perturbation Max |du|: {pre_pulse_diff:.2e} m")

    fig_path = OUTPUT_DIR / "prediction_preview.png"
    plot_wing_preview(archive, geom, sample_u_pred, fig_path)
    print(f"Saved prediction preview to {fig_path}")


if __name__ == "__main__":
    main()
