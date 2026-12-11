# Authors: Haolin Li, Chuanjie Cui, Yuyang Miao, Jinshuai Bai, Yuantong Gu, Weiqiu Chen
# Date: 2026-12-10
# Description: Train and evaluate the fixed-support 3D nonlinear half-cylinder MIKA operator.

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

from model import forward_fixed, init_fixed_model, load_checkpoint, parameter_count, save_checkpoint

###############################################################################
# Configuration
###############################################################################

REPO_ROOT = TASK_ROOT.parents[1]
DATA_PATH = REPO_ROOT / "Datasets" / "Nonlinear_Shell_3D_fixed.npz"
PRETRAINED_CKPT = REPO_ROOT / "Checkpoints" / "JAX" / "Nonlinear_Shell_3D_fixed.npz"

# Set RUN_TRAINING = False to evaluate the pretrained checkpoint directly,
# or RUN_TRAINING = True to train a new model from scratch.
RUN_TRAINING = False

EPOCHS = 200
BATCH_SIZE = 16
LEARNING_RATE = 5e-4
SEED = 20261119

OUTPUT_DIR = TASK_ROOT / "outputs_fixed"
TRAINED_CKPT_DIR = TASK_ROOT / "checkpoints_trained_fixed"


###############################################################################
# Dataset loading
###############################################################################

def load_dataset(data_path):
    """Load the 3D Neo-Hookean half-cylinder dataset and pad ragged boundary load sets."""
    if not data_path.is_file():
        print(f"Missing dataset: {data_path}")
        print("Please download Nonlinear_Shell_3D_fixed.npz and place it in the Datasets/ folder.")
        sys.exit(1)

    with np.load(data_path, allow_pickle=False) as d:
        coords_norm = d["coordinates"].astype(np.float32)
        phys_coords = d["physical_coordinates"].astype(np.float32)
        ref_load_coords = d["reference_load_coordinates"].astype(np.float32)
        src_coords = d["source_coordinates"].astype(np.float32)
        src_forces = d["source_forces"].astype(np.float32)
        src_offsets = d["source_offsets"].astype(np.int64)
        disps = d["displacements"].astype(np.float32)
        split = d["split"].astype(np.uint8)
        force_scale = float(d["force_scale"])
        disp_scale = d["displacement_scale"].astype(np.float32)

    n_cases = len(disps)
    max_slots = int(np.diff(src_offsets).max())
    p_src = np.zeros((n_cases, max_slots, 3), dtype=np.float32)
    p_frc = np.zeros((n_cases, max_slots, 3), dtype=np.float32)
    p_msk = np.zeros((n_cases, max_slots), dtype=np.float32)

    for i in range(n_cases):
        a, b = int(src_offsets[i]), int(src_offsets[i + 1])
        c = b - a
        p_src[i, :c] = src_coords[a:b]
        p_frc[i, :c] = src_forces[a:b] / force_scale
        p_msk[i, :c] = 1.0

    return {
        "coordinates": coords_norm,
        "physical_coordinates": phys_coords,
        "ref_load_coords": ref_load_coords,
        "source_coords": p_src,
        "source_forces_norm": p_frc,
        "source_mask": p_msk,
        "displacements": disps,
        "train_ids": np.flatnonzero(split == 0),
        "val_ids": np.flatnonzero(split == 1),
        "test_ids": np.flatnonzero(split == 2),
        "disp_scale": disp_scale,
    }


###############################################################################
# Adam optimizer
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
# Evaluation and deformed shell plotting
###############################################################################

predict_jit = jax.jit(forward_fixed)


def evaluate_split(params, data, case_ids):
    """Evaluate physical-unit global and median relative L2 errors on a dataset split."""
    q_coords = jnp.asarray(data["coordinates"])
    ref_load = jnp.asarray(data["ref_load_coords"])
    disp_scale = data["disp_scale"][None, None, :]
    preds = []
    for start in range(0, len(case_ids), 24):
        ids = case_ids[start : start + 24]
        u_norm = predict_jit(
            params,
            q_coords,
            jnp.asarray(data["source_coords"][ids]),
            jnp.asarray(data["source_forces_norm"][ids]),
            jnp.asarray(data["source_mask"][ids]),
            q_coords,
            ref_load,
        )
        preds.append(np.asarray(u_norm) * disp_scale)
    pred_phys = np.concatenate(preds, axis=0)
    true_phys = data["displacements"][case_ids]

    diff_sq = np.sum((pred_phys - true_phys) ** 2, axis=(1, 2), dtype=np.float64)
    true_sq = np.sum(true_phys ** 2, axis=(1, 2), dtype=np.float64)
    global_rel_l2 = float(np.sqrt(diff_sq.sum() / true_sq.sum()))
    case_rel_l2 = np.sqrt(diff_sq / np.maximum(true_sq, 1e-30))
    return global_rel_l2, float(np.median(case_rel_l2)), pred_phys


def plot_shell_preview(data, case_ids, pred_phys, save_path):
    """Plot deformed 3D half-cylinder configurations for FEM reference and MIKA prediction."""
    x0 = data["physical_coordinates"]
    u_true = data["displacements"][case_ids[0]]
    u_pred = pred_phys[0]
    mag_true = np.linalg.norm(u_true, axis=-1)
    mag_pred = np.linalg.norm(u_pred, axis=-1)
    mag_err = np.linalg.norm(u_pred - u_true, axis=-1)
    vmax = max(float(mag_true.max()), 1e-6)

    fig = plt.figure(figsize=(13, 4.2), dpi=160)
    specs = [
        ("Deformed FEM Reference |u|", x0 + u_true, mag_true, "jet", vmax),
        ("Deformed MIKA Prediction |u|", x0 + u_pred, mag_pred, "jet", vmax),
        ("Pointwise Error |u - u_FEM|", x0 + u_true, mag_err, "magma", max(float(mag_err.max()), 1e-6)),
    ]
    for idx, (title, xyz, fld, cmap, vm) in enumerate(specs, start=1):
        ax = fig.add_subplot(1, 3, idx, projection="3d")
        sc = ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=fld, s=4, cmap=cmap, vmin=0.0, vmax=vm)
        ax.set_title(title, fontsize=10)
        ax.set_axis_off()
        plt.colorbar(sc, ax=ax, fraction=0.035, pad=0.02)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)


###############################################################################
# Main training and evaluation flow
###############################################################################

def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    data = load_dataset(DATA_PATH)
    params = init_fixed_model(seed=SEED)
    print(f"3D Nonlinear Half-Cylinder MIKA (Fixed Support) | Parameters: {parameter_count(params):,}")

    if RUN_TRAINING:
        TRAINED_CKPT_DIR.mkdir(exist_ok=True)
        train_ids = data["train_ids"]
        steps_per_epoch = int(np.ceil(len(train_ids) / BATCH_SIZE))
        total_steps = EPOCHS * steps_per_epoch

        q_coords = jnp.asarray(data["coordinates"])
        ref_load = jnp.asarray(data["ref_load_coords"])
        disp_scale = jnp.asarray(data["disp_scale"])[None, None, :]
        m = jax.tree_util.tree_map(jnp.zeros_like, params)
        v = jax.tree_util.tree_map(jnp.zeros_like, params)

        def loss_fn(p, src, frc, msk, tgt_norm):
            pred = forward_fixed(p, q_coords, src, frc, msk, q_coords, ref_load)
            return jnp.mean((pred - tgt_norm) ** 2)

        @jax.jit
        def train_step(p, m_st, v_st, step_idx, src, frc, msk, tgt_norm):
            loss_val, grads = jax.value_and_grad(loss_fn)(p, src, frc, msk, tgt_norm)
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
            losses = []
            for start in pbar:
                ids = order[start : start + BATCH_SIZE]
                tgt_norm = jnp.asarray(data["displacements"][ids]) / disp_scale
                params, m, v, lv = train_step(
                    params,
                    m,
                    v,
                    jnp.asarray(step, dtype=jnp.float32),
                    jnp.asarray(data["source_coords"][ids]),
                    jnp.asarray(data["source_forces_norm"][ids]),
                    jnp.asarray(data["source_mask"][ids]),
                    tgt_norm,
                )
                step += 1
                losses.append(float(lv))

            if epoch == 1 or epoch % 10 == 0 or epoch == EPOCHS:
                val_glob, val_med, _ = evaluate_split(params, data, data["val_ids"])
                if val_glob < best_val:
                    best_val = val_glob
                    best_params = params
                    save_checkpoint(TRAINED_CKPT_DIR / "best_model.npz", best_params)
                print(
                    f"Epoch {epoch:3d}/{EPOCHS} | Train MSE: {np.mean(losses):.6f} | "
                    f"Val Global L2: {val_glob * 100:.2f}% (Med: {val_med * 100:.2f}%) | Best: {best_val * 100:.2f}%"
                )

        params = best_params
    else:
        if not PRETRAINED_CKPT.is_file():
            print(f"Missing pretrained checkpoint: {PRETRAINED_CKPT}")
            print("Please download Nonlinear_Shell_3D_fixed.npz into Checkpoints/JAX/ or set RUN_TRAINING = True.")
            sys.exit(1)
        params = load_checkpoint(PRETRAINED_CKPT, params)
        print(f"Loaded pretrained checkpoint: {PRETRAINED_CKPT.name}")

    val_glob, val_med, val_preds = evaluate_split(params, data, data["val_ids"])
    test_glob, test_med, _ = evaluate_split(params, data, data["test_ids"])
    print(f"Validation Global Relative L2 : {val_glob * 100:.2f}% (Median: {val_med * 100:.2f}%)")
    print(f"Test Global Relative L2       : {test_glob * 100:.2f}% (Median: {test_med * 100:.2f}%)")

    fig_path = OUTPUT_DIR / "prediction_preview.png"
    plot_shell_preview(data, data["val_ids"], val_preds, fig_path)
    print(f"Saved prediction preview to {fig_path}")


if __name__ == "__main__":
    main()
