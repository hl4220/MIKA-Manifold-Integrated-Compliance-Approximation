# Authors: Haolin Li, Chuanjie Cui, Yuyang Miao, Jinshuai Bai, Yuantong Gu, Weiqiu Chen
# Date: 2026-12-10
# Description: Train and evaluate the PyTorch 3D nonlinear half-cylinder MIKA operator.

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda x, **kwargs: x

TASK_ROOT = Path(__file__).resolve().parent
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from model import MIKAOperator, parameter_count

###############################################################################
# Configuration
###############################################################################

REPO_ROOT = TASK_ROOT.parents[1]
DATA_PATH = REPO_ROOT / "Datasets" / "Nonlinear_Shell_3D_fixed.npz"
PRETRAINED_CKPT = REPO_ROOT / "Checkpoints" / "PyTorch" / "Nonlinear_Shell_3D.pt"

# Set RUN_TRAINING = False to evaluate the pretrained checkpoint directly,
# or RUN_TRAINING = True to train a new model from scratch.
RUN_TRAINING = False

EPOCHS = 200
BATCH_SIZE = 16
LEARNING_RATE = 5e-4
SEED = 20261119

OUTPUT_DIR = TASK_ROOT / "outputs"
TRAINED_CKPT_DIR = TASK_ROOT / "checkpoints_trained"


###############################################################################
# Dataset loading
###############################################################################

def load_dataset(data_path):
    """Load the packed 3D nonlinear half-cylinder shell dataset."""
    if not data_path.is_file():
        print(f"Missing dataset: {data_path}")
        print("Please download Nonlinear_Shell_3D_fixed.npz and place it in the Datasets/ folder.")
        sys.exit(1)

    with np.load(data_path, allow_pickle=False) as d:
        coords = d["coordinates"].astype(np.float32)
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
    padded_src = np.zeros((n_cases, max_slots, 3), dtype=np.float32)
    padded_frc = np.zeros((n_cases, max_slots, 3), dtype=np.float32)
    padded_msk = np.zeros((n_cases, max_slots), dtype=np.float32)

    for i in range(n_cases):
        a, b = int(src_offsets[i]), int(src_offsets[i + 1])
        c = b - a
        padded_src[i, :c] = src_coords[a:b]
        padded_frc[i, :c] = src_forces[a:b] / force_scale
        padded_msk[i, :c] = 1.0

    return {
        "coordinates": coords,
        "physical_coordinates": phys_coords,
        "ref_load_coords": ref_load_coords,
        "source_coords": padded_src,
        "source_forces_norm": padded_frc,
        "source_mask": padded_msk,
        "displacements": disps,
        "train_ids": np.flatnonzero(split == 0),
        "val_ids": np.flatnonzero(split == 1),
        "test_ids": np.flatnonzero(split == 2),
        "disp_scale": disp_scale,
    }


###############################################################################
# Evaluation and visualization
###############################################################################

@torch.no_grad()
def evaluate_split(model, data, case_ids, device):
    """Compute physical-unit global and median per-case relative L2 errors."""
    model.eval()
    q_coords = torch.from_numpy(data["coordinates"]).to(device)
    ref_load = torch.from_numpy(data["ref_load_coords"]).to(device)
    disp_scale = data["disp_scale"][None, None, :]
    preds = []

    for start in range(0, len(case_ids), 32):
        ids = case_ids[start : start + 32]
        u_norm = model(
            q_coords,
            torch.from_numpy(data["source_coords"][ids]).to(device),
            torch.from_numpy(data["source_forces_norm"][ids]).to(device),
            torch.from_numpy(data["source_mask"][ids]).to(device),
            q_coords,
            ref_load,
        )
        preds.append(u_norm.cpu().numpy() * disp_scale)

    pred_phys = np.concatenate(preds, axis=0)
    true_phys = data["displacements"][case_ids]

    diff_sq = np.sum((pred_phys - true_phys) ** 2, axis=(1, 2), dtype=np.float64)
    true_sq = np.sum(true_phys ** 2, axis=(1, 2), dtype=np.float64)
    global_rel_l2 = float(np.sqrt(diff_sq.sum() / true_sq.sum()))
    case_rel_l2 = np.sqrt(diff_sq / np.maximum(true_sq, 1e-30))
    return global_rel_l2, float(np.median(case_rel_l2)), pred_phys


def plot_prediction_preview(data, case_ids, pred_phys, save_path):
    """Plot deformed 3D nonlinear shell FEM reference, MIKA prediction, and pointwise error."""
    xyz = data["physical_coordinates"]
    u_true = data["displacements"][case_ids[0]]
    u_pred = pred_phys[0]
    def_true = xyz + u_true
    def_pred = xyz + u_pred

    mag_true = np.linalg.norm(u_true, axis=-1) * 1e3
    mag_pred = np.linalg.norm(u_pred, axis=-1) * 1e3
    mag_err = np.linalg.norm(u_pred - u_true, axis=-1) * 1e3
    vmax = max(float(mag_true.max()), 1e-6)

    fig = plt.figure(figsize=(13, 4.2), dpi=160)
    specs = [
        ("FEM Deformed Shell |u| (mm)", def_true, mag_true, "jet", vmax),
        ("MIKA Deformed Shell |u| (mm)", def_pred, mag_pred, "jet", vmax),
        ("Pointwise Error |u - u_FEM| (mm)", def_true, mag_err, "magma", max(float(mag_err.max()), 1e-6)),
    ]
    for idx, (title, pts, fld, cmap, vm) in enumerate(specs, start=1):
        ax = fig.add_subplot(1, 3, idx, projection="3d")
        sc = ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=fld, s=2, cmap=cmap, vmin=0.0, vmax=vm)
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
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    OUTPUT_DIR.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = load_dataset(DATA_PATH)
    model = MIKAOperator().to(device)
    print(f"PyTorch 3D Nonlinear Half-Cylinder Shell MIKA | Parameters: {parameter_count(model):,} | Device: {device}")

    if RUN_TRAINING:
        TRAINED_CKPT_DIR.mkdir(exist_ok=True)
        tr_ids = data["train_ids"]
        disp_scale_3 = data["disp_scale"][None, None, :]
        train_ds = TensorDataset(
            torch.from_numpy(data["source_coords"][tr_ids]),
            torch.from_numpy(data["source_forces_norm"][tr_ids]),
            torch.from_numpy(data["source_mask"][tr_ids]),
            torch.from_numpy(data["displacements"][tr_ids] / disp_scale_3),
        )
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

        q_coords = torch.from_numpy(data["coordinates"]).to(device)
        ref_load = torch.from_numpy(data["ref_load_coords"]).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
        total_steps = EPOCHS * len(train_loader)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(total_steps - 1, 1), eta_min=0.05 * LEARNING_RATE
        )
        criterion = nn.MSELoss()

        best_val = float("inf")
        best_ckpt_path = TRAINED_CKPT_DIR / "best_model.pt"

        print(f"Start training for {EPOCHS} epochs...")
        for epoch in range(1, EPOCHS + 1):
            model.train()
            losses = []
            pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}", leave=False)
            for src, frc, msk, tgt in pbar:
                optimizer.zero_grad()
                pred = model(q_coords, src.to(device), frc.to(device), msk.to(device), q_coords, ref_load)
                loss = criterion(pred, tgt.to(device))
                loss.backward()
                optimizer.step()
                scheduler.step()
                losses.append(float(loss.item()))

            if epoch == 1 or epoch % 10 == 0 or epoch == EPOCHS:
                val_glob, _, _ = evaluate_split(model, data, data["val_ids"], device)
                if val_glob < best_val:
                    best_val = val_glob
                    torch.save(model.state_dict(), best_ckpt_path)
                print(
                    f"Epoch {epoch:3d}/{EPOCHS} | Train MSE: {np.mean(losses):.6f} | "
                    f"Val Global L2: {val_glob * 100:.2f}% | Best: {best_val * 100:.2f}%"
                )

        model.load_state_dict(torch.load(best_ckpt_path, map_location=device, weights_only=True))
    else:
        if not PRETRAINED_CKPT.is_file():
            print(f"Missing pretrained checkpoint: {PRETRAINED_CKPT}")
            print("Please download Nonlinear_Shell_3D.pt into Checkpoints/PyTorch/ or set RUN_TRAINING = True.")
            sys.exit(1)
        model.load_state_dict(torch.load(PRETRAINED_CKPT, map_location=device, weights_only=True))
        print(f"Loaded pretrained checkpoint: {PRETRAINED_CKPT.name}")

    val_glob, val_med, val_preds = evaluate_split(model, data, data["val_ids"], device)
    test_glob, test_med, _ = evaluate_split(model, data, data["test_ids"], device)
    print(f"Validation Global Relative L2 : {val_glob * 100:.2f}% (Median: {val_med * 100:.2f}%)")
    print(f"Test Global Relative L2       : {test_glob * 100:.2f}% (Median: {test_med * 100:.2f}%)")

    fig_path = OUTPUT_DIR / "prediction_preview.png"
    plot_prediction_preview(data, data["val_ids"], val_preds, fig_path)
    print(f"Saved prediction preview to {fig_path}")


if __name__ == "__main__":
    main()
