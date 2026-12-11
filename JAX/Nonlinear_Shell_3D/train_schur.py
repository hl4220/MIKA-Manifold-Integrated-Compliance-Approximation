# Authors: Haolin Li, Chuanjie Cui, Yuyang Miao, Jinshuai Bai, Yuantong Gu, Weiqiu Chen
# Date: 2026-12-10
# Description: Train and evaluate the variable-support single-pass nonlinear Schur-MIKA operator on the 3D half-cylinder.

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

from model import forward_schur, init_schur_model, load_checkpoint, parameter_count, save_checkpoint

###############################################################################
# Configuration
###############################################################################

REPO_ROOT = TASK_ROOT.parents[1]
DATA_PATH = REPO_ROOT / "Datasets" / "Nonlinear_Shell_3D_schur.npz"
PRETRAINED_CKPT = REPO_ROOT / "Checkpoints" / "JAX" / "Nonlinear_Shell_3D_schur.npz"

# Set RUN_TRAINING = False to evaluate the pretrained checkpoint directly,
# or RUN_TRAINING = True to train a new model from scratch.
RUN_TRAINING = False

EPOCHS = 270
BATCH_SIZE = 12
LEARNING_RATE = 6.5e-4
WEIGHT_DECAY = 1.5e-4
WARMUP_STEPS = 450
SEED = 20261130

OUTPUT_DIR = TASK_ROOT / "outputs_schur"
TRAINED_CKPT_DIR = TASK_ROOT / "checkpoints_trained_schur"


###############################################################################
# Dataset loading
###############################################################################

def load_dataset(data_path):
    """Load the variable-support Dirichlet-Neumann 3D half-cylinder dataset and pad ragged sets."""
    if not data_path.is_file():
        print(f"Missing dataset: {data_path}")
        print("Please download Nonlinear_Shell_3D_schur.npz and place it in the Datasets/ folder.")
        sys.exit(1)

    with np.load(data_path, allow_pickle=False) as d:
        coords = d["coordinates"].astype(np.float32)
        src_coords = d["source_coordinates"].astype(np.float32)
        src_forces = d["source_forces"].astype(np.float32)
        src_offsets = d["source_offsets"].astype(np.int64)
        fix_coords = d["fixed_coordinates"].astype(np.float32)
        fix_offsets = d["fixed_offsets"].astype(np.int64)
        disps = d["displacements"].astype(np.float32)
        split = d["split"].astype(np.int32)
        force_scale = float(d["force_scale"])
        disp_scale = d["displacement_scale"].astype(np.float32)

    coord_min = coords.min(axis=0).astype(np.float32)
    coord_span = (coords.max(axis=0) - coord_min).astype(np.float32)

    n_cases = len(disps)
    ns_max = int(np.diff(src_offsets).max())
    nd_max = int(np.diff(fix_offsets).max())

    p_src = np.zeros((n_cases, ns_max, 3), dtype=np.float32)
    p_frc = np.zeros((n_cases, ns_max, 3), dtype=np.float32)
    p_smk = np.zeros((n_cases, ns_max), dtype=np.float32)
    p_fix = np.zeros((n_cases, nd_max, 3), dtype=np.float32)
    p_fmk = np.zeros((n_cases, nd_max), dtype=np.float32)

    for i in range(n_cases):
        s0, s1 = int(src_offsets[i]), int(src_offsets[i + 1])
        d0, d1 = int(fix_offsets[i]), int(fix_offsets[i + 1])
        p_src[i, : s1 - s0] = src_coords[s0:s1]
        p_frc[i, : s1 - s0] = src_forces[s0:s1] / force_scale
        p_smk[i, : s1 - s0] = 1.0
        p_fix[i, : d1 - d0] = fix_coords[d0:d1]
        p_fmk[i, : d1 - d0] = 1.0

    train_ids = np.flatnonzero(split == 0)
    mean_ref_sq = float(np.mean(np.sum(disps[train_ids] ** 2, axis=(1, 2))))

    return {
        "coordinates": coords,
        "coord_min": coord_min,
        "coord_span": coord_span,
        "source_coords": p_src,
        "source_forces_norm": p_frc,
        "source_mask": p_smk,
        "fixed_coords": p_fix,
        "fixed_mask": p_fmk,
        "displacements": disps,
        "train_ids": train_ids,
        "val_ids": np.flatnonzero(split == 1),
        "test_ids": np.flatnonzero(split == 2),
        "disp_scale": disp_scale,
        "mean_ref_sq": mean_ref_sq,
    }


###############################################################################
# Warmup + cosine Adam optimizer
###############################################################################

def warmup_cosine_lr(step, cosine_steps, peak_lr, warmup_steps):
    """Linear warmup followed by cosine decay."""
    s = jnp.minimum(step, cosine_steps)
    init_lr = peak_lr * 0.06
    end_lr = peak_lr * 0.025
    warm = init_lr + (peak_lr - init_lr) * (s / jnp.maximum(warmup_steps, 1.0))
    prog = jnp.clip((s - warmup_steps) / jnp.maximum(cosine_steps - warmup_steps, 1.0), 0.0, 1.0)
    cos_v = end_lr + 0.5 * (peak_lr - end_lr) * (1.0 + jnp.cos(jnp.pi * prog))
    return jnp.where(s < warmup_steps, warm, cos_v)


def adam_update(params, grads, m, v, step, lr, weight_decay=WEIGHT_DECAY, max_grad_norm=1.0):
    """Clipped Adam update matching the N10 single-pass Schur schedule."""
    gnorm = jnp.sqrt(sum(jnp.sum(g.astype(jnp.float32) ** 2) for g in jax.tree_util.tree_leaves(grads)) + 1e-16)
    clip = jnp.minimum(1.0, max_grad_norm / gnorm)
    grads = jax.tree_util.tree_map(lambda g: (g.astype(jnp.float32) * clip).astype(g.dtype), grads)

    b1, b2 = jnp.float32(0.9), jnp.float32(0.999)
    t = step + 1.0
    lr32 = lr.astype(jnp.float32)
    wd32 = jnp.float32(weight_decay)

    m = jax.tree_util.tree_map(lambda m0, g: (b1 * m0 + (1.0 - b1) * g.astype(m0.dtype)).astype(m0.dtype), m, grads)
    v = jax.tree_util.tree_map(lambda v0, g: (b2 * v0 + (1.0 - b2) * (g.astype(v0.dtype) ** 2)).astype(v0.dtype), v, grads)
    m_hat = jax.tree_util.tree_map(lambda x: (x / (1.0 - b1 ** t)).astype(x.dtype), m)
    v_hat = jax.tree_util.tree_map(lambda x: (x / (1.0 - b2 ** t)).astype(x.dtype), v)

    def _apply(p, mh, vh):
        upd = lr32 * mh / (jnp.sqrt(vh) + 1e-8)
        if p.ndim == 2 and p.shape[0] >= 4 and p.shape[1] >= 4:
            p = p * (1.0 - lr32 * wd32)
        return (p - upd).astype(p.dtype)

    params = jax.tree_util.tree_map(_apply, params, m_hat, v_hat)
    return params, m, v


###############################################################################
# Evaluation and deformed shell plotting
###############################################################################

predict_jit = jax.jit(forward_schur)


def evaluate_split(params, data, case_ids):
    """Evaluate physical-unit global and median relative L2 errors on a dataset split."""
    q_c = jnp.asarray(data["coordinates"])
    c_min = jnp.asarray(data["coord_min"])
    c_span = jnp.asarray(data["coord_span"])
    disp_scale = data["disp_scale"][None, None, :]
    preds = []
    for start in range(0, len(case_ids), 16):
        ids = case_ids[start : start + 16]
        u_norm = predict_jit(
            params,
            q_c,
            jnp.asarray(data["source_coords"][ids]),
            jnp.asarray(data["source_forces_norm"][ids]),
            jnp.asarray(data["source_mask"][ids]),
            jnp.asarray(data["fixed_coords"][ids]),
            jnp.asarray(data["fixed_mask"][ids]),
            c_min,
            c_span,
        )
        preds.append(np.asarray(u_norm) * disp_scale)
    pred_phys = np.concatenate(preds, axis=0)
    true_phys = data["displacements"][case_ids]

    diff_sq = np.sum((pred_phys - true_phys) ** 2, axis=(1, 2), dtype=np.float64)
    true_sq = np.sum(true_phys ** 2, axis=(1, 2), dtype=np.float64)
    global_rel_l2 = float(np.sqrt(diff_sq.sum() / true_sq.sum()))
    case_rel_l2 = np.sqrt(diff_sq / np.maximum(true_sq, 1e-30))
    return global_rel_l2, float(np.mean(case_rel_l2)), float(np.median(case_rel_l2)), pred_phys


def plot_shell_preview(data, case_ids, pred_phys, save_path):
    """Plot deformed 3D half-cylinder configurations for FEM reference and Schur-MIKA."""
    x0 = data["coordinates"]
    u_true = data["displacements"][case_ids[0]]
    u_pred = pred_phys[0]
    mag_true = np.linalg.norm(u_true, axis=-1)
    mag_pred = np.linalg.norm(u_pred, axis=-1)
    mag_err = np.linalg.norm(u_pred - u_true, axis=-1)
    vmax = max(float(mag_true.max()), 1e-6)

    fig = plt.figure(figsize=(13, 4.2), dpi=160)
    specs = [
        ("Deformed FEM Reference |u| (mm)", x0 + u_true, mag_true, "jet", vmax),
        ("Deformed Schur-MIKA |u| (mm)", x0 + u_pred, mag_pred, "jet", vmax),
        ("Pointwise Error (mm)", x0 + u_true, mag_err, "magma", max(float(mag_err.max()), 1e-6)),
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
    params = init_schur_model(seed=SEED)
    print(f"3D Nonlinear Half-Cylinder Schur-MIKA (Variable Support) | Parameters: {parameter_count(params):,}")

    if RUN_TRAINING:
        TRAINED_CKPT_DIR.mkdir(exist_ok=True)
        train_ids = data["train_ids"]
        steps_per_epoch = len(train_ids) // BATCH_SIZE
        total_steps = EPOCHS * steps_per_epoch
        cosine_steps = int(0.90 * total_steps)

        q_c = jnp.asarray(data["coordinates"])
        c_min = jnp.asarray(data["coord_min"])
        c_span = jnp.asarray(data["coord_span"])
        d_scale = jnp.asarray(data["disp_scale"])[None, None, :]
        mean_ref_sq = jnp.float32(data["mean_ref_sq"])

        m = jax.tree_util.tree_map(jnp.zeros_like, params)
        v = jax.tree_util.tree_map(jnp.zeros_like, params)

        def loss_fn(p, src, frc, smk, fix, fmk, u_ref_p):
            u_pred_n = forward_schur(p, q_c, src, frc, smk, fix, fmk, c_min, c_span)
            u_pred_p = u_pred_n * d_scale
            err_sq = jnp.sum((u_pred_p - u_ref_p) ** 2, axis=(1, 2))
            ref_sq = jnp.sum(u_ref_p ** 2, axis=(1, 2)) + 1e-12
            phys_mse = jnp.mean(err_sq) / mean_ref_sq
            rel_mse_clip = jnp.mean(jnp.minimum(err_sq / ref_sq, 4.0))
            root_rel = jnp.mean(jnp.sqrt((err_sq + 1e-6) / ref_sq))
            return (0.50 * phys_mse + 0.25 * rel_mse_clip + 0.25 * root_rel).astype(jnp.float32)

        @jax.jit
        def train_step(p, m_st, v_st, step_idx, src, frc, smk, fix, fmk, u_ref_p):
            loss_val, grads = jax.value_and_grad(loss_fn)(p, src, frc, smk, fix, fmk, u_ref_p)
            lr = warmup_cosine_lr(step_idx + 1.0, cosine_steps, LEARNING_RATE, WARMUP_STEPS)
            p, m_st, v_st = adam_update(p, grads, m_st, v_st, step_idx, lr)
            return p, m_st, v_st, loss_val

        rng = np.random.default_rng(SEED)
        step = 0
        best_val = float("inf")
        best_params = params

        print(f"Start training for {EPOCHS} epochs...")
        for epoch in range(1, EPOCHS + 1):
            order = rng.permutation(train_ids)[: steps_per_epoch * BATCH_SIZE]
            pbar = tqdm(range(0, len(order), BATCH_SIZE), desc=f"Epoch {epoch}/{EPOCHS}", leave=False)
            losses = []
            for start in pbar:
                ids = order[start : start + BATCH_SIZE]
                params, m, v, lv = train_step(
                    params,
                    m,
                    v,
                    jnp.asarray(step, dtype=jnp.float32),
                    jnp.asarray(data["source_coords"][ids]),
                    jnp.asarray(data["source_forces_norm"][ids]),
                    jnp.asarray(data["source_mask"][ids]),
                    jnp.asarray(data["fixed_coords"][ids]),
                    jnp.asarray(data["fixed_mask"][ids]),
                    jnp.asarray(data["displacements"][ids]),
                )
                step += 1
                losses.append(float(lv))

            if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS:
                val_glob, val_mean, val_med, _ = evaluate_split(params, data, data["val_ids"])
                val_score = 0.5 * val_glob + 0.5 * val_mean
                if val_score < best_val:
                    best_val = val_score
                    best_params = params
                    save_checkpoint(TRAINED_CKPT_DIR / "best_model.npz", best_params)
                print(
                    f"Epoch {epoch:3d}/{EPOCHS} | Train Loss: {np.mean(losses):.5f} | "
                    f"Val Global L2: {val_glob * 100:.2f}% (Med: {val_med * 100:.2f}%) | Best Score: {best_val * 100:.2f}%"
                )

        params = best_params
    else:
        if not PRETRAINED_CKPT.is_file():
            print(f"Missing pretrained checkpoint: {PRETRAINED_CKPT}")
            print("Please download Nonlinear_Shell_3D_schur.npz into Checkpoints/JAX/ or set RUN_TRAINING = True.")
            sys.exit(1)
        params = load_checkpoint(PRETRAINED_CKPT, params)
        print(f"Loaded pretrained checkpoint: {PRETRAINED_CKPT.name}")

    val_glob, _, val_med, val_preds = evaluate_split(params, data, data["val_ids"])
    test_glob, _, test_med, _ = evaluate_split(params, data, data["test_ids"])
    print(f"Validation Global Relative L2 : {val_glob * 100:.2f}% (Median: {val_med * 100:.2f}%)")
    print(f"Test Global Relative L2       : {test_glob * 100:.2f}% (Median: {test_med * 100:.2f}%)")

    fig_path = OUTPUT_DIR / "prediction_preview.png"
    plot_shell_preview(data, data["val_ids"], val_preds, fig_path)
    print(f"Saved prediction preview to {fig_path}")


if __name__ == "__main__":
    main()
