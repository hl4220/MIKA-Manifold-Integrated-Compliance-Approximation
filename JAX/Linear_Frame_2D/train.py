# Authors: Haolin Li, Chuanjie Cui, Yuyang Miao, Jinshuai Bai, Yuantong Gu, Weiqiu Chen
# Date: 2026-12-10
# Description: Train and evaluate the 2D linear-frame MIKA compliance operator.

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
DATA_PATH = REPO_ROOT / "Datasets" / "Linear_Frame_2D.npz"
PRETRAINED_CKPT = REPO_ROOT / "Checkpoints" / "JAX" / "Linear_Frame_2D.npz"

# Set RUN_TRAINING = False to evaluate the pretrained checkpoint directly,
# or RUN_TRAINING = True to train a new model from scratch.
RUN_TRAINING = False

EPOCHS = 500
BATCH_SIZE = 16
LEARNING_RATE = 5e-4
SEED = 20261113

OUTPUT_DIR = TASK_ROOT / "outputs"
TRAINED_CKPT_DIR = TASK_ROOT / "checkpoints_trained"


###############################################################################
# Dataset loading
###############################################################################

def load_dataset(data_path):
    """Load the packed 2D square-frame dataset and pad variable-length source sets."""
    if not data_path.is_file():
        print(f"Missing dataset: {data_path}")
        print("Please download Linear_Frame_2D.npz and place it in the Datasets/ folder.")
        sys.exit(1)

    with np.load(data_path, allow_pickle=False) as d:
        coords = d["coordinates"].astype(np.float32)
        elements = d["elements"].astype(np.int32)
        src_coords = d["source_coordinates"].astype(np.float32)
        src_forces = d["source_forces"].astype(np.float32)
        src_offsets = d["source_offsets"].astype(np.int64)
        disps = d["displacements"].astype(np.float32)
        split = d["split"].astype(np.uint8)
        force_scale = float(d["force_scale"])
        disp_scale = float(d["displacement_scale"])

    n_cases = len(disps)
    counts = np.diff(src_offsets)
    max_slots = int(counts.max())

    padded_src = np.zeros((n_cases, max_slots, 2), dtype=np.float32)
    padded_frc = np.zeros((n_cases, max_slots, 2), dtype=np.float32)
    padded_msk = np.zeros((n_cases, max_slots), dtype=np.float32)

    for i in range(n_cases):
        a, b = int(src_offsets[i]), int(src_offsets[i + 1])
        c = b - a
        padded_src[i, :c] = src_coords[a:b]
        padded_frc[i, :c] = src_forces[a:b] / force_scale
        padded_msk[i, :c] = 1.0

    return {
        "coordinates": coords,
        "elements": elements,
        "source_coords": padded_src,
        "source_forces_norm": padded_frc,
        "source_mask": padded_msk,
        "displacements": disps,
        "train_ids": np.flatnonzero(split == 0),
        "val_ids": np.flatnonzero(split == 1),
        "test_ids": np.flatnonzero(split == 2),
        "force_scale": force_scale,
        "disp_scale": disp_scale,
    }


###############################################################################
# Adam optimizer and single training step
###############################################################################

def cosine_lr(step, total_steps, initial_lr):
    """Cosine learning-rate schedule decaying to 5% of initial_lr."""
    phase = jnp.pi * step / jnp.maximum(total_steps - 1, 1)
    return initial_lr * (0.05 + 0.95 * 0.5 * (1.0 + jnp.cos(phase)))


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
# Evaluation and visualization
###############################################################################

predict_jit = jax.jit(forward)


def evaluate_split(params, data, case_ids):
    """Compute physical-unit global and per-case relative L2 errors on a dataset split."""
    query_coords = jnp.asarray(data["coordinates"])
    preds = []
    for start in range(0, len(case_ids), 32):
        ids = case_ids[start : start + 32]
        u_norm = predict_jit(
            params,
            query_coords,
            jnp.asarray(data["source_coords"][ids]),
            jnp.asarray(data["source_forces_norm"][ids]),
            jnp.asarray(data["source_mask"][ids]),
        )
        preds.append(np.asarray(u_norm) * data["disp_scale"])
    pred_phys = np.concatenate(preds, axis=0)
    true_phys = data["displacements"][case_ids]

    diff_sq = np.sum((pred_phys - true_phys) ** 2, axis=(1, 2), dtype=np.float64)
    true_sq = np.sum(true_phys ** 2, axis=(1, 2), dtype=np.float64)
    global_rel_l2 = float(np.sqrt(diff_sq.sum() / true_sq.sum()))
    case_rel_l2 = np.sqrt(diff_sq / np.maximum(true_sq, 1e-30))
    return global_rel_l2, float(np.median(case_rel_l2)), pred_phys


def plot_prediction_preview(data, case_ids, pred_phys, save_path):
    """Plot deformed FEM reference, MIKA prediction, and pointwise error for a sample case."""
    coords = data["coordinates"]
    u_true = data["displacements"][case_ids[0]] * 1e3
    u_pred = pred_phys[0] * 1e3
    err_mag = np.linalg.norm(u_pred - u_true, axis=-1)
    u_mag_true = np.linalg.norm(u_true, axis=-1)
    u_mag_pred = np.linalg.norm(u_pred, axis=-1)
    vmax = max(float(u_mag_true.max()), 1e-6)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), dpi=160)
    titles = ["FEM Reference |u| (mm)", "MIKA Prediction |u| (mm)", "Pointwise Error |u - u_FEM| (mm)"]
    fields = [u_mag_true, u_mag_pred, err_mag]
    cmaps = ["jet", "jet", "magma"]
    vmaxs = [vmax, vmax, max(float(err_mag.max()), 1e-6)]

    for ax, title, fld, cmap, vm in zip(axes, titles, fields, cmaps, vmaxs):
        sc = ax.scatter(coords[:, 0], coords[:, 1], c=fld, s=6, cmap=cmap, vmin=0.0, vmax=vm)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=10)
        ax.axis("off")
        plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)


###############################################################################
# Main training and evaluation flow
###############################################################################

def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    data = load_dataset(DATA_PATH)
    params = init_model(seed=SEED)
    print(f"2D Linear Frame MIKA | Parameters: {parameter_count(params):,}")

    if RUN_TRAINING:
        TRAINED_CKPT_DIR.mkdir(exist_ok=True)
        train_ids = data["train_ids"]
        steps_per_epoch = int(np.ceil(len(train_ids) / BATCH_SIZE))
        total_steps = EPOCHS * steps_per_epoch

        query_coords = jnp.asarray(data["coordinates"])
        m = jax.tree_util.tree_map(jnp.zeros_like, params)
        v = jax.tree_util.tree_map(jnp.zeros_like, params)

        def loss_fn(p, src, frc, msk, tgt):
            pred = forward(p, query_coords, src, frc, msk)
            return jnp.mean((pred - tgt) ** 2)

        @jax.jit
        def train_step(p, m_st, v_st, step_idx, src, frc, msk, tgt):
            loss_val, grads = jax.value_and_grad(loss_fn)(p, src, frc, msk, tgt)
            p, m_st, v_st = adam_update(p, grads, m_st, v_st, step_idx, total_steps, LEARNING_RATE)
            return p, m_st, v_st, loss_val

        rng = np.random.default_rng(SEED)
        step = 0
        best_val = float("inf")
        best_params = params

        print(f"Start training for {EPOCHS} epochs...")
        for epoch in range(1, EPOCHS + 1):
            order = rng.permutation(train_ids)
            pbar = tqdm(range(0, len(order), BATCH_SIZE), desc=f"Epoch {epoch}/{EPOCHS}", leave=False)
            epoch_losses = []
            for start in pbar:
                ids = order[start : start + BATCH_SIZE]
                tgt = data["displacements"][ids] / data["disp_scale"]
                params, m, v, loss_val = train_step(
                    params,
                    m,
                    v,
                    jnp.asarray(step, dtype=jnp.float32),
                    jnp.asarray(data["source_coords"][ids]),
                    jnp.asarray(data["source_forces_norm"][ids]),
                    jnp.asarray(data["source_mask"][ids]),
                    jnp.asarray(tgt),
                )
                step += 1
                epoch_losses.append(float(loss_val))

            if epoch == 1 or epoch % 10 == 0 or epoch == EPOCHS:
                val_glob, val_med, _ = evaluate_split(params, data, data["val_ids"])
                if val_glob < best_val:
                    best_val = val_glob
                    best_params = params
                    save_checkpoint(TRAINED_CKPT_DIR / "best_model.npz", best_params)
                print(
                    f"Epoch {epoch:3d}/{EPOCHS} | Train MSE: {np.mean(epoch_losses):.6f} | "
                    f"Val Global L2: {val_glob * 100:.2f}% | Best: {best_val * 100:.2f}%"
                )

        params = best_params
    else:
        if not PRETRAINED_CKPT.is_file():
            print(f"Missing pretrained checkpoint: {PRETRAINED_CKPT}")
            print("Please download Linear_Frame_2D.npz into Checkpoints/JAX/ or set RUN_TRAINING = True.")
            sys.exit(1)
        params = load_checkpoint(PRETRAINED_CKPT, params)
        print(f"Loaded pretrained checkpoint: {PRETRAINED_CKPT.name}")

    val_glob, val_med, val_preds = evaluate_split(params, data, data["val_ids"])
    test_glob, test_med, _ = evaluate_split(params, data, data["test_ids"])
    print(f"Validation Global Relative L2 : {val_glob * 100:.2f}% (Median: {val_med * 100:.2f}%)")
    print(f"Test Global Relative L2       : {test_glob * 100:.2f}% (Median: {test_med * 100:.2f}%)")

    fig_path = OUTPUT_DIR / "prediction_preview.png"
    plot_prediction_preview(data, data["val_ids"], val_preds, fig_path)
    print(f"Saved prediction preview to {fig_path}")


if __name__ == "__main__":
    main()
