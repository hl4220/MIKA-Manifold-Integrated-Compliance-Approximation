# Authors: Haolin Li, Chuanjie Cui, Yuyang Miao, Jinshuai Bai, Yuantong Gu, Weiqiu Chen
# Date: 2026-12-10
# Description: Train and evaluate the PyTorch 2D brittle-fracture MIKA operator across biaxial crack trajectories.

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda x, **kwargs: x

TASK_ROOT = Path(__file__).resolve().parent
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from model import MIKAFractureOperator, parameter_count

###############################################################################
# Configuration
###############################################################################

REPO_ROOT = TASK_ROOT.parents[1]
DATA_PATH = REPO_ROOT / "Datasets" / "Brittle_Fracture_2D.npz"
PRETRAINED_CKPT = REPO_ROOT / "Checkpoints" / "PyTorch" / "Brittle_Fracture_2D.pt"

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
        data = {k: d[k] for k in d.files if include_train or not k.startswith("tr_")}
    return data


###############################################################################
# Evaluation and crack-trajectory visualization
###############################################################################

@torch.no_grad()
def evaluate_split(model, data, device, prefix="va"):
    """Evaluate area-weighted global relative L2, crack IoU@0.8, and boundary false damage on a dataset split."""
    model.eval()
    q_xy = torch.from_numpy(data["mesh_coordinates_mm"]).to(device)
    area_w = torch.from_numpy(data["area_weights"]).to(device)
    src_xy = torch.from_numpy(data["source_coordinates_mm"]).to(device)
    src_comp = torch.from_numpy(data["source_components"]).to(device)
    src_w = torch.from_numpy(data["source_weights"]).to(device)

    area_w_np = data["area_weights"].astype(np.float64)
    area_w_np = area_w_np / area_w_np.sum()

    loads = data[f"{prefix}_loads_mm"]
    true_d = data[f"{prefix}_damage"]
    n_states = len(loads)
    preds = np.empty_like(true_d)

    for start in range(0, n_states, 64):
        stop = min(n_states, start + 64)
        b_loads = torch.from_numpy(loads[start:stop]).to(device)
        preds[start:stop] = model(b_loads, q_xy, area_w, src_xy, src_comp, src_w).cpu().numpy()

    err_sq = np.sum(((preds - true_d) ** 2) * area_w_np[None, :], axis=1, dtype=np.float64)
    ref_sq = np.sum((true_d ** 2) * area_w_np[None, :], axis=1, dtype=np.float64)
    global_rel_l2 = float(np.sqrt(err_sq.sum() / ref_sq.sum()))

    pred_hi = preds >= 0.8
    true_hi = true_d >= 0.8
    inter = float(np.sum((pred_hi & true_hi) * area_w_np[None, :]))
    union = float(np.sum((pred_hi | true_hi) * area_w_np[None, :]))
    iou_08 = inter / max(union, 1e-30)

    b_mask = data["boundary_mask"].astype(bool)
    max_bd = float(preds[:, b_mask].max())
    return global_rel_l2, iou_08, max_bd, preds


def plot_crack_trajectory_preview(data, preds, save_path):
    """Plot final crack-phase-field state on the first validation ray."""
    xy = data["mesh_coordinates_mm"]
    elems = data["elements"]
    quad_tris = np.vstack([elems[:, [0, 1, 2]], elems[:, [0, 2, 3]]])
    tris = mtri.Triangulation(xy[:, 0], xy[:, 1], quad_tris)
    end_idx = int(data["va_ray_offsets"][1]) - 1

    d_true = data["va_damage"][end_idx]
    d_pred = preds[end_idx]
    d_err = np.abs(d_pred - d_true)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), dpi=160)
    specs = [
        ("Phase-Field FEM Damage d", d_true, "jet", 1.0),
        ("MIKA Predicted Damage d", d_pred, "jet", 1.0),
        ("Pointwise Error |d - d_FEM|", d_err, "magma", max(float(d_err.max()), 1e-4)),
    ]
    for ax, (title, fld, cmap, vm) in zip(axes, specs):
        tc = ax.tripcolor(tris, fld, shading="gouraud", cmap=cmap, vmin=0.0, vmax=vm)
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
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    OUTPUT_DIR.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = load_dataset(DATA_PATH, include_train=RUN_TRAINING)
    model = MIKAFractureOperator().to(device)
    print(f"PyTorch 2D Brittle Fracture MIKA | Parameters: {parameter_count(model):,} | Device: {device}")

    if RUN_TRAINING:
        TRAINED_CKPT_DIR.mkdir(exist_ok=True)
        train_ds = TensorDataset(
            torch.from_numpy(data["tr_loads_mm"]),
            torch.from_numpy(data["tr_damage"]),
            torch.from_numpy(data["tr_state_weights"]),
        )
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

        q_xy = torch.from_numpy(data["mesh_coordinates_mm"]).to(device)
        area_w = torch.from_numpy(data["area_weights"]).to(device)
        norm_area_w = area_w / area_w.sum()
        src_xy = torch.from_numpy(data["source_coordinates_mm"]).to(device)
        src_comp = torch.from_numpy(data["source_components"]).to(device)
        src_w = torch.from_numpy(data["source_weights"]).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
        total_steps = EPOCHS * len(train_loader)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(total_steps - 1, 1), eta_min=1e-5
        )

        best_val = float("inf")
        best_ckpt_path = TRAINED_CKPT_DIR / "best_model.pt"

        print(f"Start training for {EPOCHS} epochs...")
        for epoch in range(1, EPOCHS + 1):
            model.train()
            losses = []
            pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}", leave=False)
            for b_loads, b_tgt, b_sw in pbar:
                optimizer.zero_grad()
                pred = model(b_loads.to(device), q_xy, area_w, src_xy, src_comp, src_w)
                per_state = (((pred - b_tgt.to(device)) ** 2) * norm_area_w[None, :]).sum(dim=1)
                loss = (per_state * b_sw.to(device)).mean()
                loss.backward()
                optimizer.step()
                scheduler.step()
                losses.append(float(loss.item()))

            val_glob, iou_08, _, _ = evaluate_split(model, data, device, prefix="va")
            if val_glob < best_val:
                best_val = val_glob
                torch.save(model.state_dict(), best_ckpt_path)
            print(
                f"Epoch {epoch:3d}/{EPOCHS} | Train Loss: {np.mean(losses):.6f} | "
                f"Val Global L2: {val_glob * 100:.2f}% | IoU@0.8: {iou_08 * 100:.2f}% | Best: {best_val * 100:.2f}%"
            )

        model.load_state_dict(torch.load(best_ckpt_path, map_location=device, weights_only=True))
    else:
        if not PRETRAINED_CKPT.is_file():
            print(f"Missing pretrained checkpoint: {PRETRAINED_CKPT}")
            print("Please download Brittle_Fracture_2D.pt into Checkpoints/PyTorch/ or set RUN_TRAINING = True.")
            sys.exit(1)
        model.load_state_dict(torch.load(PRETRAINED_CKPT, map_location=device, weights_only=True))
        print(f"Loaded pretrained checkpoint: {PRETRAINED_CKPT.name}")

    val_glob, val_iou, val_bd, val_preds = evaluate_split(model, data, device, prefix="va")
    print(
        f"Validation | Global Relative L2: {val_glob * 100:.2f}% | "
        f"Crack IoU@0.8: {val_iou * 100:.2f}% | Max Boundary Damage: {val_bd:.4f}"
    )
    if "te_loads_mm" in data:
        test_glob, test_iou, test_bd, _ = evaluate_split(model, data, device, prefix="te")
        print(
            f"Test       | Global Relative L2: {test_glob * 100:.2f}% | "
            f"Crack IoU@0.8: {test_iou * 100:.2f}% | Max Boundary Damage: {test_bd:.4f}"
        )

    fig_path = OUTPUT_DIR / "prediction_preview.png"
    plot_crack_trajectory_preview(data, val_preds, fig_path)
    print(f"Saved prediction preview to {fig_path}")


if __name__ == "__main__":
    main()
