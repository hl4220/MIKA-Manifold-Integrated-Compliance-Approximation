# Authors: Haolin Li, Chuanjie Cui, Yuyang Miao, Jinshuai Bai, Yuantong Gu, Weiqiu Chen
# Date: 2026-12-10
# Description: Train and evaluate the PyTorch 2D Omega-arch elastoplasticity MIKA operator.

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

from model import MIKAElastoplasticOperator, parameter_count

###############################################################################
# Configuration
###############################################################################

REPO_ROOT = TASK_ROOT.parents[1]
DATA_PATH = REPO_ROOT / "Datasets" / "Arch_Elastoplasticity_2D.npz"
PRETRAINED_CKPT = REPO_ROOT / "Checkpoints" / "PyTorch" / "Arch_Elastoplasticity_2D.pt"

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
        data = {k: d[k] for k in d.files if include_train or not k.startswith("tr_")}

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
# Closed-loop rollout evaluation and preview visualization
###############################################################################

@torch.no_grad()
def evaluate_split(model, data, device, prefix="va"):
    """Evaluate 20-step closed-loop elastoplastic rollouts across all paths in a dataset split."""
    model.eval()
    coords = torch.from_numpy(data["coordinates"]).to(device)
    hist_w = torch.from_numpy(data["history_weights"]).to(device)
    gx_h = torch.from_numpy(data["gx_h"]).to(device)
    gy_h = torch.from_numpy(data["gy_h"]).to(device)
    free_mask = torch.from_numpy(data["free_node_mask"]).to(device)
    update_ratio = torch.from_numpy(data["update_ratio"]).to(device)

    hist_before = data[f"{prefix}_hist_before"]
    hist_after = data[f"{prefix}_hist_after"]
    src_coords = data[f"{prefix}_src_coords"]
    src_df = data[f"{prefix}_src_df"]
    src_mask = data[f"{prefix}_src_mask"]

    n_paths = len(hist_after)
    pred_hist = np.zeros_like(hist_after)

    for start in range(0, n_paths, 20):
        stop = min(n_paths, start + 20)
        _, h_out = model.rollout_sequence(
            coords,
            hist_w,
            gx_h,
            gy_h,
            free_mask,
            update_ratio,
            torch.from_numpy(hist_before[start:stop, 0]).to(device),
            torch.from_numpy(src_coords[start:stop]).to(device),
            torch.from_numpy(src_df[start:stop]).to(device),
            torch.from_numpy(src_mask[start:stop]).to(device),
        )
        pred_hist[start:stop] = h_out.cpu().numpy()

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
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    OUTPUT_DIR.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = load_dataset(DATA_PATH, include_train=RUN_TRAINING)
    model = MIKAElastoplasticOperator().to(device)
    print(f"PyTorch 2D Omega-Arch Elastoplasticity MIKA | Parameters: {parameter_count(model):,} | Device: {device}")

    if RUN_TRAINING:
        TRAINED_CKPT_DIR.mkdir(exist_ok=True)
        train_ds = TensorDataset(
            torch.from_numpy(data["tr_hist_before"]),
            torch.from_numpy(data["tr_hist_after"]),
            torch.from_numpy(data["tr_target_inc"]),
            torch.from_numpy(data["tr_src_coords"]),
            torch.from_numpy(data["tr_src_df"]),
            torch.from_numpy(data["tr_src_mask"]),
        )
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

        coords = torch.from_numpy(data["coordinates"]).to(device)
        hist_w = torch.from_numpy(data["history_weights"]).to(device)
        gx_h = torch.from_numpy(data["gx_h"]).to(device)
        gy_h = torch.from_numpy(data["gy_h"]).to(device)
        free_mask = torch.from_numpy(data["free_node_mask"]).to(device)
        update_ratio = torch.from_numpy(data["update_ratio"]).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
        total_steps = EPOCHS * len(train_loader)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(total_steps - 1, 1), eta_min=0.05 * LEARNING_RATE
        )

        best_val = float("inf")
        best_ckpt_path = TRAINED_CKPT_DIR / "best_model.pt"

        print(f"Start training for {EPOCHS} epochs...")
        for epoch in range(1, EPOCHS + 1):
            model.train()
            losses = []
            pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}", leave=False)
            for h_bef, h_aft, tgt_inc, s_xy, s_df, s_msk in pbar:
                h_bef = h_bef.to(device)
                h_aft = h_aft.to(device)
                tgt_inc = tgt_inc.to(device)
                s_xy = s_xy.to(device)
                s_df = s_df.to(device)
                s_msk = s_msk.to(device)

                optimizer.zero_grad()
                geom = model.precompute_sequence_geometry(coords, hist_w, s_xy, s_msk)
                t_preds = [model.forward_step(geom, gx_h, gy_h, coords, h_bef[:, t], s_df[:, t], free_mask) for t in range(s_df.shape[1])]
                t_pred = torch.stack(t_preds, dim=1)
                _, r_hist = model.rollout_sequence(coords, hist_w, gx_h, gy_h, free_mask, update_ratio, h_bef[:, 0], s_xy, s_df, s_msk)

                loss_t = (t_pred[..., :2] - tgt_inc[..., :2]).pow(2).mean() + 0.5 * (t_pred[..., 2:] - tgt_inc[..., 2:]).pow(2).mean()
                loss_r = (r_hist[..., :2] - h_aft[..., :2]).pow(2).mean() + 0.5 * (r_hist[..., 2:] - h_aft[..., 2:]).pow(2).mean()
                loss = loss_t + 0.5 * loss_r
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                losses.append(float(loss.item()))

            if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS:
                u_mean, _, _, dice, _ = evaluate_split(model, data, device, prefix="va")
                if u_mean < best_val:
                    best_val = u_mean
                    torch.save(model.state_dict(), best_ckpt_path)
                print(
                    f"Epoch {epoch:3d}/{EPOCHS} | Train Loss: {np.mean(losses):.6f} | "
                    f"Val Final u Mean L2: {u_mean * 100:.2f}% | Plastic Dice: {dice:.3f} | Best: {best_val * 100:.2f}%"
                )

        model.load_state_dict(torch.load(best_ckpt_path, map_location=device, weights_only=True))
    else:
        if not PRETRAINED_CKPT.is_file():
            print(f"Missing pretrained checkpoint: {PRETRAINED_CKPT}")
            print("Please download Arch_Elastoplasticity_2D.pt into Checkpoints/PyTorch/ or set RUN_TRAINING = True.")
            sys.exit(1)
        model.load_state_dict(torch.load(PRETRAINED_CKPT, map_location=device, weights_only=True))
        print(f"Loaded pretrained checkpoint: {PRETRAINED_CKPT.name}")

    va_mean, va_med, va_peeq, va_dice, pred_hist = evaluate_split(model, data, device, prefix="va")
    print(
        f"Validation | Final u Mean L2: {va_mean * 100:.2f}% (Median: {va_med * 100:.2f}%) | "
        f"PEEQ L2: {va_peeq * 100:.2f}% | Plastic Dice: {va_dice:.3f}"
    )
    if "te_hist_after" in data:
        te_mean, te_med, te_peeq, te_dice, _ = evaluate_split(model, data, device, prefix="te")
        print(
            f"Test       | Final u Mean L2: {te_mean * 100:.2f}% (Median: {te_med * 100:.2f}%) | "
            f"PEEQ L2: {te_peeq * 100:.2f}% | Plastic Dice: {te_dice:.3f}"
        )

    fig_path = OUTPUT_DIR / "prediction_preview.png"
    plot_arch_preview(data, pred_hist, fig_path)
    print(f"Saved prediction preview to {fig_path}")


if __name__ == "__main__":
    main()
