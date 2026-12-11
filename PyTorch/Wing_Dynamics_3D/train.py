# Authors: Haolin Li, Chuanjie Cui, Yuyang Miao, Jinshuai Bai, Yuantong Gu, Weiqiu Chen
# Date: 2026-12-10
# Description: Train and evaluate the PyTorch 3D wing-box shell causal spatiotemporal MIKA operator.

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda x, **kwargs: x

TASK_ROOT = Path(__file__).resolve().parent
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from model import CausalSpacetimeMIKA, parameter_count

###############################################################################
# Configuration
###############################################################################

REPO_ROOT = TASK_ROOT.parents[1]
DATA_PATH = REPO_ROOT / "Datasets" / "Wing_Dynamics_3D.npz"
PRETRAINED_CKPT = REPO_ROOT / "Checkpoints" / "PyTorch" / "Wing_Dynamics_3D.pt"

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


class WingTrajectoryDataset(Dataset):
    """Trajectory dataset normalizing unsteady pressure, displacement, and shell strain."""

    def __init__(self, p_arr, u_arr, eps_arr, p_scale, u_scale, eps_scales):
        self.p_arr = p_arr
        self.u_arr = u_arr
        self.eps_arr = eps_arr
        self.p_scale = p_scale
        self.u_scale = u_scale
        self.eps_scales = eps_scales[None, None, :]

    def __len__(self):
        return len(self.p_arr)

    def __getitem__(self, idx):
        p = torch.from_numpy(self.p_arr[idx].astype(np.float32) / self.p_scale)
        u = torch.from_numpy(self.u_arr[idx].astype(np.float32) / self.u_scale)
        e = torch.from_numpy(self.eps_arr[idx].astype(np.float32) / self.eps_scales)
        return p, u, e


def geom_tensors_on_device(geom, device):
    """Move fixed wing reference geometry tensors to the target device."""
    return (
        torch.from_numpy(geom["skin_centroids_norm"]).to(device),
        torch.from_numpy(geom["skin_unit_normal"]).to(device),
        torch.from_numpy(geom["skin_area_weights"]).to(device),
        torch.from_numpy(geom["t_grid_default_s"]).to(device),
        torch.from_numpy(geom["nodes_norm"]).to(device),
        torch.from_numpy(geom["quad_centroids_norm"]).to(device),
        torch.from_numpy(geom["quad_E0"]).to(device),
        torch.from_numpy(geom["quad_static_cond"]).to(device),
        torch.from_numpy(geom["dnorm_dphys"]).to(device),
    )


###############################################################################
# Evaluation, temporal causality check, and visualization
###############################################################################

@torch.no_grad()
def evaluate_split(model, archive, geom, g_tensors, device, split_name="val"):
    """Evaluate physical-unit displacement and equivalent shell strain global relative L2 on a trajectory split."""
    model.eval()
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
        p_norm = torch.from_numpy(split_p[start:stop].astype(np.float32) / p_scale).to(device)
        u_n, e_n = model(p_norm, *g_tensors)
        u_pred = u_n.cpu().numpy().astype(np.float64) * u_scale
        e_pred = e_n.cpu().numpy().astype(np.float64) * eps_scales[None, None, None, :]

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
    u_base, _ = model(torch.from_numpy(p0).to(device), *g_tensors)
    u_pert, _ = model(torch.from_numpy(p0 + dp).to(device), *g_tensors)
    pre_pulse_diff = float(np.max(np.abs((u_pert - u_base).cpu().numpy()[:, t_s < 0.80])))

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
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    OUTPUT_DIR.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    archive, geom = load_dataset(DATA_PATH)
    g_tensors = geom_tensors_on_device(geom, device)
    model = CausalSpacetimeMIKA().to(device)
    print(f"PyTorch 3D Wing-Box Shell Causal Spatiotemporal MIKA | Parameters: {parameter_count(model):,} | Device: {device}")

    if RUN_TRAINING:
        TRAINED_CKPT_DIR.mkdir(exist_ok=True)
        train_ds = WingTrajectoryDataset(
            archive["train_p_skin_Pa"],
            archive["train_u_m"],
            archive["train_eps4"],
            float(geom["pressure_scale_Pa"]),
            float(geom["u_isotropic_scale_m"]),
            geom["eps4_channel_scales"],
        )
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

        u_fl_sq = (float(geom["u_case_rms_floor_m"]) / float(geom["u_isotropic_scale_m"])) ** 2
        e_fl_sq = (float(geom["eps_eq_case_rms_floor"]) / float(geom["eps4_channel_scales"][3])) ** 2

        total_steps = EPOCHS * len(train_loader)
        warmup_steps = WARMUP_EPOCHS * len(train_loader)
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

        def _lr_lambda(step):
            if step < warmup_steps:
                return (step + 1.0) / max(float(warmup_steps), 1.0)
            prog = min(max((step - warmup_steps) / max(float(total_steps - 1 - warmup_steps), 1.0), 0.0), 1.0)
            return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
        best_val = float("inf")
        best_ckpt_path = TRAINED_CKPT_DIR / "best_model.pt"

        print(f"Start training for {EPOCHS} epochs...")
        for epoch in range(1, EPOCHS + 1):
            model.train()
            losses = []
            pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}", leave=False)
            for b_pn, b_un, b_en in pbar:
                b_pn, b_un, b_en = b_pn.to(device), b_un.to(device), b_en.to(device)
                optimizer.zero_grad()
                up, ep = model(b_pn, *g_tensors)

                du_sq = (up - b_un).pow(2).mean(dim=(1, 2, 3))
                tu_sq = b_un.pow(2).mean(dim=(1, 2, 3))
                loss_u = 0.5 * du_sq.mean() + 0.5 * (du_sq / (tu_sq + u_fl_sq)).mean()

                de_sq = (ep - b_en).pow(2).mean(dim=(1, 2, 3))
                te_sq = b_en.pow(2).mean(dim=(1, 2, 3))
                loss_e = 0.5 * de_sq.mean() + 0.5 * (de_sq / (te_sq + e_fl_sq)).mean()

                loss = loss_u + 0.5 * loss_e
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                losses.append(float(loss.item()))

            if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS:
                u_l2, eq_l2, _, _ = evaluate_split(model, archive, geom, g_tensors, device, split_name="val")
                if u_l2 < best_val:
                    best_val = u_l2
                    torch.save(model.state_dict(), best_ckpt_path)
                print(
                    f"Epoch {epoch:3d}/{EPOCHS} | Train Loss: {np.mean(losses):.6f} | "
                    f"Val u Global L2: {u_l2 * 100:.2f}% | Val eps_eq L2: {eq_l2 * 100:.2f}% | Best: {best_val * 100:.2f}%"
                )

        model.load_state_dict(torch.load(best_ckpt_path, map_location=device, weights_only=True))
    else:
        if not PRETRAINED_CKPT.is_file():
            print(f"Missing pretrained checkpoint: {PRETRAINED_CKPT}")
            print("Please download Wing_Dynamics_3D.pt into Checkpoints/PyTorch/ or set RUN_TRAINING = True.")
            sys.exit(1)
        model.load_state_dict(torch.load(PRETRAINED_CKPT, map_location=device, weights_only=True))
        print(f"Loaded pretrained checkpoint: {PRETRAINED_CKPT.name}")

    val_u, val_eq, pre_pulse_diff, sample_u_pred = evaluate_split(model, archive, geom, g_tensors, device, split_name="val")
    print(f"Validation | Displacement Global L2: {val_u * 100:.3f}% | Equivalent Strain Global L2: {val_eq * 100:.3f}%")
    if "test_p_skin_Pa" in archive.files:
        te_u, te_eq, _, _ = evaluate_split(model, archive, geom, g_tensors, device, split_name="test")
        print(f"Test       | Displacement Global L2: {te_u * 100:.3f}% | Equivalent Strain Global L2: {te_eq * 100:.3f}%")
    print(f"Strict Causality Pre-Pulse Perturbation Max |du|: {pre_pulse_diff:.2e} m")

    fig_path = OUTPUT_DIR / "prediction_preview.png"
    plot_wing_preview(archive, geom, sample_u_pred, fig_path)
    print(f"Saved prediction preview to {fig_path}")


if __name__ == "__main__":
    main()
