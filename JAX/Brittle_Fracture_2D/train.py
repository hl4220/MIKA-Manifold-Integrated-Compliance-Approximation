# Authors: Haolin Li, Chuanjie Cui, Yuyang Miao, Jinshuai Bai, Yuantong Gu, Weiqiu Chen
# Date: 2026-12-10
# Description: Train and evaluate the 2D brittle-fracture MIKA operator across biaxial crack-growth trajectories.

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

from model import forward, init_model, load_checkpoint, parameter_count, save_checkpoint

###############################################################################
# Configuration
###############################################################################

REPO_ROOT = TASK_ROOT.parents[1]
DATA_PATH = REPO_ROOT / "Datasets" / "Brittle_Fracture_2D.npz"
PRETRAINED_CKPT = REPO_ROOT / "Checkpoints" / "JAX" / "Brittle_Fracture_2D.npz"

# Set RUN_TRAINING = False to evaluate the pretrained checkpoint directly,
# or RUN_TRAINING = True to train a new model from scratch.
RUN_TRAINING = False

EPOCHS = 100
BATCH_SIZE = 8
LEARNING_RATE = 5e-4
SEED = 20261116

OUTPUT_DIR = TASK_ROOT / "outputs"
TRAINED_CKPT_DIR = TASK_ROOT / "checkpoints_trained"


###############################################################################
# Dataset loading
###############################################################################

def load_dataset(data_path, include_train=True):
    """Load the packed 2D double-edge-notched phase-field fracture dataset."""
    if not data_path.is_file():
        print(f"Missing dataset: {data_path}")
        print("Please download Brittle_Fracture_2D.npz and place it in the Datasets/ folder.")
        sys.exit(1)

    with np.load(data_path, allow_pickle=False) as d:
        data = {
            k: d[k]
            for k in d.files
            if include_train or not k.startswith("tr_")
        }
    return data


###############################################################################
# Adam optimizer
###############################################################################

def cosine_lr(step, total_steps, initial_lr):
    """Cosine learning-rate schedule decaying to 1e-5."""
    frac = jnp.clip(step / jnp.maximum(total_steps - 1.0, 1.0), 0.0, 1.0)
    return 1e-5 + (initial_lr - 1e-5) * 0.5 * (1.0 + jnp.cos(jnp.pi * frac))


def adam_update(params, grads, m, v, step, total_steps, initial_lr):
    """Standard Adam parameter update."""
    b1, b2 = 0.9, 0.999
    m = jax.tree_util.tree_map(lambda m0, g: b1 * m0 + (1.0 - b1) * g, m, grads)
    v = jax.tree_util.tree_map(lambda v0, g: b2 * v0 + (1.0 - b2) * (g ** 2), v, grads)
    t = step + 1.0
    m_hat = jax.tree_util.tree_map(lambda x: x / (1.0 - b1 ** t), m)
    v_hat = jax.tree_util.tree_map(lambda x: x / (1.0 - b2 ** t), v)
    lr = cosine_lr(step, total_steps, initial_lr)
    params = jax.tree_util.tree_map(lambda p, mh, vh: p - lr * mh / (jnp.sqrt(vh) + 1e-8), params, m_hat, v_hat)
    return params, m, v


###############################################################################
# Evaluation and crack-trajectory visualization
###############################################################################

predict_jit = jax.jit(forward)


def evaluate_split(params, data, prefix="va"):
    """Evaluate area-weighted global relative L2, crack IoU@0.8, and boundary false damage on a dataset split."""
    q_xy = jnp.asarray(data["mesh_coordinates_mm"])
    area_w_np = data["area_weights"].astype(np.float64)
    area_w_np = area_w_np / area_w_np.sum()
    area_w = jnp.asarray(data["area_weights"])
    src_xy = jnp.asarray(data["source_coordinates_mm"])
    src_comp = jnp.asarray(data["source_components"])
    src_w = jnp.asarray(data["source_weights"])

    loads = data[f"{prefix}_loads_mm"]
    true_d = data[f"{prefix}_damage"]
    n_states = len(loads)
    preds = np.empty_like(true_d)

    for start in range(0, n_states, 64):
        stop = min(n_states, start + 64)
        preds[start:stop] = np.asarray(
            predict_jit(params, jnp.asarray(loads[start:stop]), q_xy, area_w, src_xy, src_comp, src_w)
        )

    err_sq = np.sum(((preds - true_d) ** 2) * area_w_np[None, :], axis=1, dtype=np.float64)
    ref_sq = np.sum((true_d ** 2) * area_w_np[None, :], axis=1, dtype=np.float64)
    global_rel_l2 = float(np.sqrt(err_sq.sum() / ref_sq.sum()))

    pred_hi = preds >= 0.8
    true_hi = true_d >= 0.8
    inter = float(np.sum((pred_hi & true_hi) * area_w_np[None, :]))
    union = float(np.sum((pred_hi | true_hi) * area_w_np[None, :]))
    iou_08 = inter / max(union, 1e-30)

    b_mask = data["boundary_mask"].astype(bool)
    max_boundary_d = float(preds[:, b_mask].max())
    return global_rel_l2, iou_08, max_boundary_d, preds


def plot_crack_trajectory_preview(data, preds, save_path):
    """Plot final crack phase-field damage d(x, y) on a representative validation loading ray."""
    offsets = data["va_ray_offsets"]
    final_idx = int(offsets[1] - 1)
    coords = data["mesh_coordinates_mm"]
    elems = data["elements"]
    tris = np.vstack([elems[:, [0, 1, 2]], elems[:, [0, 2, 3]]])
    triang = mtri.Triangulation(coords[:, 0], coords[:, 1], tris)

    d_true = data["va_damage"][final_idx]
    d_pred = preds[final_idx]
    d_err = np.abs(d_pred - d_true)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), dpi=160)
    specs = [
        ("FEM Phase-Field Damage d", d_true, "jet", 1.0),
        ("MIKA Predicted Damage d", d_pred, "jet", 1.0),
        ("Absolute Error |d - d_FEM|", d_err, "magma", max(float(d_err.max()), 1e-4)),
    ]
    for ax, (title, fld, cmap, vm) in zip(axes, specs):
        tc = ax.tripcolor(triang, fld, shading="gouraud", cmap=cmap, vmin=0.0, vmax=vm)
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
    print(f"2D Brittle Fracture MIKA | Parameters: {parameter_count(params):,}")

    if RUN_TRAINING:
        TRAINED_CKPT_DIR.mkdir(exist_ok=True)
        tr_loads = data["tr_loads_mm"]
        tr_damage = data["tr_damage"]
        tr_weights = data["tr_state_weights"]
        n_train = len(tr_loads)
        steps_per_epoch = int(np.ceil(n_train / BATCH_SIZE))
        total_steps = EPOCHS * steps_per_epoch

        q_xy = jnp.asarray(data["mesh_coordinates_mm"])
        area_w = jnp.asarray(data["area_weights"])
        norm_area_w = area_w / jnp.sum(area_w)
        src_xy = jnp.asarray(data["source_coordinates_mm"])
        src_comp = jnp.asarray(data["source_components"])
        src_w = jnp.asarray(data["source_weights"])

        m = jax.tree_util.tree_map(jnp.zeros_like, params)
        v = jax.tree_util.tree_map(jnp.zeros_like, params)

        def loss_fn(p, b_loads, b_target, b_sw):
            pred = forward(p, b_loads, q_xy, area_w, src_xy, src_comp, src_w)
            per_state = jnp.sum(((pred - b_target) ** 2) * norm_area_w[None, :], axis=1)
            return jnp.mean(per_state * b_sw)

        @jax.jit
        def train_step(p, m_st, v_st, step_idx, b_loads, b_target, b_sw):
            lv, grads = jax.value_and_grad(loss_fn)(p, b_loads, b_target, b_sw)
            p, m_st, v_st = adam_update(p, grads, m_st, v_st, step_idx, total_steps, LEARNING_RATE)
            return p, m_st, v_st, lv

        step = 0
        best_val = float("inf")
        best_params = params

        print(f"Start training for {EPOCHS} epochs ({n_train:,} fracture states/epoch)...")
        for epoch in range(1, EPOCHS + 1):
            rng = np.random.default_rng(np.random.SeedSequence((SEED, epoch)))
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
                    jnp.asarray(tr_loads[ids]),
                    jnp.asarray(tr_damage[ids]),
                    jnp.asarray(tr_weights[ids]),
                )
                step += 1
                losses.append(float(lv))

            val_glob, iou_08, max_bd, _ = evaluate_split(params, data, prefix="va")
            if val_glob < best_val:
                best_val = val_glob
                best_params = params
                save_checkpoint(TRAINED_CKPT_DIR / "best_model.npz", best_params)
            print(
                f"Epoch {epoch:3d}/{EPOCHS} | Train Loss: {np.mean(losses):.6f} | "
                f"Val Global L2: {val_glob * 100:.2f}% | IoU@0.8: {iou_08 * 100:.2f}% | Best: {best_val * 100:.2f}%"
            )

        params = best_params
    else:
        if not PRETRAINED_CKPT.is_file():
            print(f"Missing pretrained checkpoint: {PRETRAINED_CKPT}")
            print("Please download Brittle_Fracture_2D.npz into Checkpoints/JAX/ or set RUN_TRAINING = True.")
            sys.exit(1)
        params = load_checkpoint(PRETRAINED_CKPT, params)
        print(f"Loaded pretrained checkpoint: {PRETRAINED_CKPT.name}")

    val_glob, val_iou, val_bd, val_preds = evaluate_split(params, data, prefix="va")
    print(
        f"Validation | Global Relative L2: {val_glob * 100:.2f}% | "
        f"Crack IoU@0.8: {val_iou * 100:.2f}% | Max Boundary Damage: {val_bd:.4f}"
    )
    if "te_loads_mm" in data:
        test_glob, test_iou, test_bd, _ = evaluate_split(params, data, prefix="te")
        print(
            f"Test       | Global Relative L2: {test_glob * 100:.2f}% | "
            f"Crack IoU@0.8: {test_iou * 100:.2f}% | Max Boundary Damage: {test_bd:.4f}"
        )

    fig_path = OUTPUT_DIR / "prediction_preview.png"
    plot_crack_trajectory_preview(data, val_preds, fig_path)
    print(f"Saved prediction preview to {fig_path}")


if __name__ == "__main__":
    main()
