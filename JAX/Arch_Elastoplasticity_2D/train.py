# Authors: Haolin Li, Chuanjie Cui, Yuyang Miao, Jinshuai Bai, Yuantong Gu, Weiqiu Chen
# Date: 2026-12-10
# Description: Train and evaluate the 2D Omega-arch incremental elastoplasticity MIKA operator.

from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np

try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda x, **kwargs: x

TASK_ROOT = Path(__file__).resolve().parent
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from model import (
    build_static_mls_operators,
    forward_step,
    init_model,
    load_checkpoint,
    parameter_count,
    precompute_sequence_geometry,
    rollout_sequence,
    save_checkpoint,
)

###############################################################################
# Configuration
###############################################################################

REPO_ROOT = TASK_ROOT.parents[1]
DATA_PATH = REPO_ROOT / "Datasets" / "Arch_Elastoplasticity_2D.npz"
PRETRAINED_CKPT = REPO_ROOT / "Checkpoints" / "JAX" / "Arch_Elastoplasticity_2D.npz"

# Set RUN_TRAINING = False to evaluate the pretrained checkpoint directly,
# or RUN_TRAINING = True to train a new model from scratch.
RUN_TRAINING = False

EPOCHS = 200
BATCH_SIZE = 8
LEARNING_RATE = 3e-4
SEED = 20261816

OUTPUT_DIR = TASK_ROOT / "outputs"
TRAINED_CKPT_DIR = TASK_ROOT / "checkpoints_trained"


###############################################################################
# Dataset loading
###############################################################################

def load_dataset(data_path, include_train=True):
    """Load the 20-step 2D Omega-arch elastoplasticity trajectory dataset."""
    if not data_path.is_file():
        print(f"Missing dataset: {data_path}")
        print("Please download Arch_Elastoplasticity_2D.npz and place it in the Datasets/ folder.")
        sys.exit(1)

    with np.load(data_path, allow_pickle=False) as d:
        data = {
            k: d[k]
            for k in d.files
            if include_train or not k.startswith("tr_")
        }

    prefixes = ("tr", "va", "te") if include_train else ("va", "te")
    for prefix in prefixes:
        if f"{prefix}_src_counts" in data:
            counts = data[f"{prefix}_src_counts"]
            max_ns = data[f"{prefix}_src_coords"].shape[1]
            data[f"{prefix}_src_mask"] = (np.arange(max_ns)[None, :] < counts[:, None]).astype(np.float32)

    hist_scale = np.concatenate([data["history_u_scale"], data["history_z_scale"]]).astype(np.float32)
    delta_scale = np.concatenate([data["delta_u_scale"], data["delta_z_scale"]]).astype(np.float32)
    data["update_ratio"] = (delta_scale / hist_scale).astype(np.float32)
    return data


###############################################################################
# Adam optimizer
###############################################################################

def cosine_lr(step, total_steps, initial_lr):
    """Cosine learning-rate decay to 5% of initial_lr."""
    prog = jnp.clip(step / jnp.maximum(total_steps - 1.0, 1.0), 0.0, 1.0)
    return initial_lr * (0.05 + 0.95 * 0.5 * (1.0 + jnp.cos(jnp.pi * prog)))


def adam_update(params, grads, m, v, step, total_steps, initial_lr, max_grad_norm=1.0):
    """Clipped Adam parameter update."""
    gnorm = jnp.sqrt(sum(jnp.sum(g ** 2) for g in jax.tree_util.tree_leaves(grads)) + 1e-30)
    clip = jnp.minimum(1.0, max_grad_norm / gnorm)
    grads = jax.tree_util.tree_map(lambda g: g * clip, grads)

    b1, b2 = 0.9, 0.999
    t = step + 1.0
    m = jax.tree_util.tree_map(lambda m0, g: b1 * m0 + (1.0 - b1) * g, m, grads)
    v = jax.tree_util.tree_map(lambda v0, g: b2 * v0 + (1.0 - b2) * (g ** 2), v, grads)
    m_hat = jax.tree_util.tree_map(lambda x: x / (1.0 - b1 ** t), m)
    v_hat = jax.tree_util.tree_map(lambda x: x / (1.0 - b2 ** t), v)
    lr = cosine_lr(step, total_steps, initial_lr)
    params = jax.tree_util.tree_map(lambda p, mh, vh: p - lr * mh / (jnp.sqrt(vh) + 1e-8), params, m_hat, v_hat)
    return params, m, v


###############################################################################
# Closed-loop rollout evaluation and preview visualization
###############################################################################

rollout_jit = jax.jit(rollout_sequence)


def evaluate_split(params, data, prefix="va"):
    """Evaluate 20-step closed-loop elastoplastic rollouts across all paths in a dataset split."""
    coords = jnp.asarray(data["coordinates"])
    hist_w = jnp.asarray(data["history_weights"])
    free_mask = jnp.asarray(data["free_node_mask"])
    update_ratio = jnp.asarray(data["update_ratio"])
    sf = tuple(float(x) for x in data["strain_factors"])
    gx_h, gy_h = build_static_mls_operators(coords, hist_w, sf)

    hist_before = data[f"{prefix}_hist_before"]
    hist_after = data[f"{prefix}_hist_after"]
    src_coords = data[f"{prefix}_src_coords"]
    src_df = data[f"{prefix}_src_df"]
    src_mask = data[f"{prefix}_src_mask"]

    n_paths = len(hist_after)
    pred_hist = np.zeros_like(hist_after)
    for start in range(0, n_paths, 20):
        stop = min(n_paths, start + 20)
        _, h_out = rollout_jit(
            params,
            coords,
            hist_w,
            gx_h,
            gy_h,
            free_mask,
            update_ratio,
            jnp.asarray(hist_before[start:stop, 0]),
            jnp.asarray(src_coords[start:stop]),
            jnp.asarray(src_df[start:stop]),
            jnp.asarray(src_mask[start:stop]),
        )
        pred_hist[start:stop] = np.asarray(h_out)

    u_scale = data["history_u_scale"][None, None, :]
    peeq_scale = float(data["history_z_scale"][3])

    u_pred_T = pred_hist[:, -1, :, :2].astype(np.float64) * u_scale
    u_true_T = hist_after[:, -1, :, :2].astype(np.float64) * u_scale
    u_rel_l2 = np.sqrt(
        np.sum((u_pred_T - u_true_T) ** 2, axis=(1, 2))
        / np.maximum(np.sum(u_true_T ** 2, axis=(1, 2)), 1e-30)
    )

    p_pred_T = pred_hist[:, -1, :, 5].astype(np.float64) * peeq_scale
    p_true_T = hist_after[:, -1, :, 5].astype(np.float64) * peeq_scale
    peeq_rel = np.sqrt(np.mean((p_pred_T - p_true_T) ** 2, axis=1) / (np.mean(p_true_T ** 2, axis=1) + 1e-8))
    dices = (
        2.0 * np.sum((p_pred_T > 1e-4) & (p_true_T > 1e-4), axis=1) + 1e-12
    ) / (np.sum(p_pred_T > 1e-4, axis=1) + np.sum(p_true_T > 1e-4, axis=1) + 1e-12)

    return float(np.mean(u_rel_l2)), float(np.median(u_rel_l2)), float(np.mean(peeq_rel)), float(np.mean(dices)), pred_hist


def plot_arch_preview(data, pred_hist, save_path):
    """Plot final deformed Omega-arch equivalent plastic strain (PEEQ) for FEM reference and MIKA."""
    coords_mm = data["coordinates_mm"]
    elems = data["elements"]
    tris = np.vstack([elems[:, [0, 1, 2]], elems[:, [0, 2, 3]]])

    u_scale = data["history_u_scale"][None, :]
    peeq_scale = float(data["history_z_scale"][3])

    idx = 1
    xy_true = coords_mm + data["va_hist_after"][idx, -1, :, :2] * u_scale
    xy_pred = coords_mm + pred_hist[idx, -1, :, :2] * u_scale
    peeq_true = data["va_hist_after"][idx, -1, :, 5] * peeq_scale
    peeq_pred = pred_hist[idx, -1, :, 5] * peeq_scale
    u_err = np.linalg.norm(xy_pred - xy_true, axis=-1)
    vmax = max(float(peeq_true.max()), 1e-5)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), dpi=160)
    specs = [
        ("Deformed FEM PEEQ", mtri.Triangulation(xy_true[:, 0], xy_true[:, 1], tris), peeq_true, "jet", vmax),
        ("Deformed MIKA PEEQ", mtri.Triangulation(xy_pred[:, 0], xy_pred[:, 1], tris), peeq_pred, "jet", vmax),
        ("Displacement Error |u - u_FEM| (mm)", mtri.Triangulation(xy_true[:, 0], xy_true[:, 1], tris), u_err, "magma", max(float(u_err.max()), 1e-4)),
    ]
    for ax, (title, tr_mesh, fld, cmap, vm) in zip(axes, specs):
        tc = ax.tripcolor(tr_mesh, fld, shading="gouraud", cmap=cmap, vmin=0.0, vmax=vm)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=10)
        ax.axis("off")
        plt.colorbar(tc, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)


###############################################################################
# Main training and evaluation flow
###############################################################################

def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    data = load_dataset(DATA_PATH, include_train=RUN_TRAINING)
    params = init_model(seed=SEED)
    print(f"2D Omega-Arch Elastoplasticity MIKA | Parameters: {parameter_count(params):,}")

    if RUN_TRAINING:
        TRAINED_CKPT_DIR.mkdir(exist_ok=True)
        n_train = len(data["tr_hist_after"])
        steps_per_epoch = int(np.ceil(n_train / BATCH_SIZE))
        total_steps = EPOCHS * steps_per_epoch

        coords = jnp.asarray(data["coordinates"])
        hist_w = jnp.asarray(data["history_weights"])
        free_mask = jnp.asarray(data["free_node_mask"])
        update_ratio = jnp.asarray(data["update_ratio"])
        sf = tuple(float(x) for x in data["strain_factors"])
        gx_h, gy_h = build_static_mls_operators(coords, hist_w, sf)

        m = jax.tree_util.tree_map(jnp.zeros_like, params)
        v = jax.tree_util.tree_map(jnp.zeros_like, params)

        def loss_fn(p, h_before, h_after, tgt_inc, s_xy, s_df, s_msk):
            geom = precompute_sequence_geometry(p, coords, hist_w, s_xy, s_msk)

            def _t_step(_, inp):
                hb, df = inp
                return None, forward_step(p, geom, gx_h, gy_h, coords, hb, df, free_mask)

            _, t_pred = jax.lax.scan(_t_step, None, (jnp.swapaxes(h_before, 0, 1), jnp.swapaxes(s_df, 0, 1)))
            t_pred = jnp.swapaxes(t_pred, 0, 1)

            _, r_hist = rollout_sequence(p, coords, hist_w, gx_h, gy_h, free_mask, update_ratio, h_before[:, 0], s_xy, s_df, s_msk)

            loss_t = jnp.mean((t_pred[..., :2] - tgt_inc[..., :2]) ** 2) + 0.5 * jnp.mean((t_pred[..., 2:] - tgt_inc[..., 2:]) ** 2)
            loss_r = jnp.mean((r_hist[..., :2] - h_after[..., :2]) ** 2) + 0.5 * jnp.mean((r_hist[..., 2:] - h_after[..., 2:]) ** 2)
            return loss_t + 0.5 * loss_r

        @jax.jit
        def train_step(p, m_st, v_st, step_idx, h_before, h_after, tgt_inc, s_xy, s_df, s_msk):
            lv, grads = jax.value_and_grad(loss_fn)(p, h_before, h_after, tgt_inc, s_xy, s_df, s_msk)
            p, m_st, v_st = adam_update(p, grads, m_st, v_st, step_idx, total_steps, LEARNING_RATE)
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
                    jnp.asarray(data["tr_hist_before"][ids]),
                    jnp.asarray(data["tr_hist_after"][ids]),
                    jnp.asarray(data["tr_target_inc"][ids]),
                    jnp.asarray(data["tr_src_coords"][ids]),
                    jnp.asarray(data["tr_src_df"][ids]),
                    jnp.asarray(data["tr_src_mask"][ids]),
                )
                step += 1
                losses.append(float(lv))

            if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS:
                u_mean, _, _, dice, _ = evaluate_split(params, data, prefix="va")
                if u_mean < best_val:
                    best_val = u_mean
                    best_params = params
                    save_checkpoint(TRAINED_CKPT_DIR / "best_model.npz", best_params)
                print(
                    f"Epoch {epoch:3d}/{EPOCHS} | Train Loss: {np.mean(losses):.6f} | "
                    f"Val Final u Mean L2: {u_mean * 100:.2f}% | Plastic Dice: {dice:.3f} | Best: {best_val * 100:.2f}%"
                )

        params = best_params
    else:
        if not PRETRAINED_CKPT.is_file():
            print(f"Missing pretrained checkpoint: {PRETRAINED_CKPT}")
            print("Please download Arch_Elastoplasticity_2D.npz into Checkpoints/JAX/ or set RUN_TRAINING = True.")
            sys.exit(1)
        params = load_checkpoint(PRETRAINED_CKPT, params)
        print(f"Loaded pretrained checkpoint: {PRETRAINED_CKPT.name}")

    va_mean, va_med, va_peeq, va_dice, pred_hist = evaluate_split(params, data, prefix="va")
    print(
        f"Validation | Final u Mean L2: {va_mean * 100:.2f}% (Median: {va_med * 100:.2f}%) | "
        f"PEEQ L2: {va_peeq * 100:.2f}% | Plastic Dice: {va_dice:.3f}"
    )
    if "te_hist_after" in data:
        te_mean, te_med, te_peeq, te_dice, _ = evaluate_split(params, data, prefix="te")
        print(
            f"Test       | Final u Mean L2: {te_mean * 100:.2f}% (Median: {te_med * 100:.2f}%) | "
            f"PEEQ L2: {te_peeq * 100:.2f}% | Plastic Dice: {te_dice:.3f}"
        )

    fig_path = OUTPUT_DIR / "prediction_preview.png"
    plot_arch_preview(data, pred_hist, fig_path)
    print(f"Saved prediction preview to {fig_path}")


if __name__ == "__main__":
    main()
