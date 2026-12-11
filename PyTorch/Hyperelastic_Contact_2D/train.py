# Authors: Haolin Li, Chuanjie Cui, Yuyang Miao, Jinshuai Bai, Yuantong Gu, Weiqiu Chen
# Date: 2026-12-10
# Description: Train and evaluate the PyTorch single-ring hyperelastic MIKA neural operator.

from pathlib import Path
import sys

from matplotlib.collections import PolyCollection
import matplotlib.pyplot as plt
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

from model import MIKAHyperelasticOperator, parameter_count

###############################################################################
# Configuration
###############################################################################

REPO_ROOT = TASK_ROOT.parents[1]
DATA_PATH = REPO_ROOT / "Datasets" / "Hyperelastic_Contact_2D.npz"
PRETRAINED_CKPT = REPO_ROOT / "Checkpoints" / "PyTorch" / "Hyperelastic_Contact_2D.pt"

# Set RUN_TRAINING = False to evaluate the pretrained checkpoint directly,
# or RUN_TRAINING = True to train the neural operator from scratch.
RUN_TRAINING = False

EPOCHS = 400
BATCH_SIZE = 64
LEARNING_RATE = 1.5e-3
SEED = 20261125

OUTPUT_DIR = TASK_ROOT / "outputs"
TRAINED_CKPT_DIR = TASK_ROOT / "checkpoints_trained"


###############################################################################
# Dataset loading
###############################################################################

def load_dataset(data_path):
    """Load the single-ring hyperelastic neural-operator dataset."""
    if not data_path.is_file():
        print(f"Missing dataset: {data_path}")
        print("Please download Hyperelastic_Contact_2D.npz and place it in the Datasets/ folder.")
        sys.exit(1)

    with np.load(data_path, allow_pickle=False) as d:
        split = d["split"].astype(np.uint8)
        tr_idx = np.flatnonzero(split == 0)
        va_idx = np.flatnonzero(split == 1)
        te_idx = np.flatnonzero(split == 2)
        coords = d["coordinates"].astype(np.float64)
        u_full = d["u_full"].astype(np.float64)

        return {
            "coordinates": coords,
            "elements": d["elements"].astype(np.int32),
            "outer_nodes": d["outer_nodes"].astype(np.int32),
            "interior_nodes": d["interior_nodes"].astype(np.int32),
            "outer_weights": d["outer_weights"].astype(np.float64),
            "lambda_0": d["lambda_0"].astype(np.float64),
            "phi_m": d["phi_m"].astype(np.float64),
            "phi_aux": d["phi_aux"].astype(np.float64),
            "harmonic_lift": d["harmonic_lift"].astype(np.float64),
            "coord_scale": float(np.max(np.abs(coords))),
            "disp_scale": float(np.max(np.abs(u_full[tr_idx]))),
            "q": d["q"].astype(np.float64),
            "r_aux": d["r_aux"].astype(np.float64),
            "energy": d["energy"].astype(np.float64),
            "u_full": u_full,
            "tr_idx": tr_idx,
            "va_idx": va_idx,
            "te_idx": te_idx,
        }


###############################################################################
# Evaluation and deformed-ring visualization
###############################################################################

@torch.no_grad()
def evaluate_split(model, data, idx, device):
    """Evaluate boundary shape, strain energy, and full-field interior displacement relative L2 errors."""
    model.eval()
    q_ev = data["q"][idx]
    r_ev = data["r_aux"][idx]
    e_ev = data["energy"][idx]
    u_ev = data["u_full"][idx]

    r_preds, e_preds, u_preds = [], [], []
    for i0 in range(0, len(q_ev), 64):
        qb = torch.from_numpy(q_ev[i0 : i0 + 64]).to(device)
        rp, _, ep, up = model(qb)
        r_preds.append(rp.cpu().numpy())
        e_preds.append(ep.cpu().numpy())
        u_preds.append(up.cpu().numpy())

    r_pred = np.concatenate(r_preds, axis=0)
    e_pred = np.concatenate(e_preds, axis=0)
    u_pred = np.concatenate(u_preds, axis=0)

    b_rel = float(np.sqrt(np.sum((r_pred - r_ev) ** 2) / max(np.sum(q_ev ** 2) + np.sum(r_ev ** 2), 1e-30)))
    e_rel = float(np.sqrt(np.sum((e_pred - e_ev) ** 2) / max(np.sum(e_ev ** 2), 1e-30)))
    u_rel = float(np.sqrt(np.sum((u_pred - u_ev) ** 2) / max(np.sum(u_ev ** 2), 1e-30)))
    return b_rel, e_rel, u_rel, u_pred


def plot_ring_preview(data, idx, u_pred_all, save_path):
    """Plot the most-deformed single-ring Q4 mesh comparison (FEM vs MIKA vs pointwise error)."""
    coords = data["coordinates"]
    elems = data["elements"]
    u_true_all = data["u_full"][idx]
    pick = int(np.argmax(np.linalg.norm(u_true_all.reshape(len(u_true_all), -1), axis=1)))

    u_t = u_true_all[pick]
    u_p = u_pred_all[pick]
    def_t = coords + u_t
    def_p = coords + u_p

    mag_t = np.mean(np.linalg.norm(u_t, axis=-1)[elems], axis=1)
    mag_p = np.mean(np.linalg.norm(u_p, axis=-1)[elems], axis=1)
    mag_e = np.mean(np.linalg.norm(u_p - u_t, axis=-1)[elems], axis=1)
    vmax = max(float(mag_t.max()), 1e-6)

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0), dpi=160)
    specs = [
        (def_t, mag_t, "jet", vmax, "FEM Reference Deformed Ring |u| (m)"),
        (def_p, mag_p, "jet", vmax, "MIKA Predicted Ring |u| (m)"),
        (def_t, mag_e, "magma", max(float(mag_e.max()), 1e-6), "Pointwise Error |u - u_FEM| (m)"),
    ]
    for ax, (xy, val, cmap, vm, title) in zip(axes, specs):
        poly = PolyCollection(xy[elems], array=val, cmap=cmap, edgecolors="none")
        poly.set_clim(0.0, vm)
        ax.add_collection(poly)
        ax.autoscale_view()
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=10)
        ax.axis("off")
        plt.colorbar(poly, ax=ax, fraction=0.046, pad=0.04)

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

    data = load_dataset(DATA_PATH)
    model = MIKAHyperelasticOperator().to(device)
    print(f"PyTorch 2D Hyperelastic Annulus MIKA | Parameters: {parameter_count(model):,} | Device: {device}")

    if RUN_TRAINING:
        TRAINED_CKPT_DIR.mkdir(exist_ok=True)
        tr_idx = data["tr_idx"]
        model.bind_geometry_and_scales(data, data["q"][tr_idx], data["r_aux"][tr_idx], data["energy"][tr_idx])

        train_ds = TensorDataset(
            torch.from_numpy(data["q"][tr_idx]),
            torch.from_numpy(data["r_aux"][tr_idx]),
            torch.from_numpy(data["energy"][tr_idx]),
            torch.from_numpy(data["u_full"][tr_idx]),
        )
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

        e_floor = float(np.quantile(data["energy"][tr_idx], 0.20)) + 1.0e-7
        u_floor = float(np.quantile(np.linalg.norm(data["u_full"][tr_idx].reshape(len(tr_idx), -1), axis=1), 0.15)) + 1.0e-7
        r_rms_sq = float(model.r_rms.item() ** 2) * data["r_aux"].shape[1]
        disp_sc_sq = data["disp_scale"] ** 2

        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
        total_steps = EPOCHS * len(train_loader)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(total_steps - 1, 1), eta_min=0.02 * LEARNING_RATE
        )

        best_val = float("inf")
        best_ckpt_path = TRAINED_CKPT_DIR / "best_model.pt"

        print(f"Start training for {EPOCHS} epochs...")
        for epoch in range(1, EPOCHS + 1):
            model.train()
            losses = []
            pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}", leave=False)
            for qb, rb, eb, ub_full in pbar:
                qb, rb, eb, ub_full = qb.to(device), rb.to(device), eb.to(device), ub_full.to(device)
                optimizer.zero_grad()

                r_pred, u_b_pred, _, _ = model(qb)
                e_pred = model.predict_energy(qb, u_b_pred.detach())
                u_pred = model.predict_full_field(u_b_pred.detach())

                loss_b = (r_pred - rb).pow(2).sum(dim=1).mean() / r_rms_sq
                loss_e = (((e_pred - eb) / (eb + e_floor)) ** 2).mean()
                du = (u_pred - ub_full).reshape(qb.shape[0], -1)
                tn = torch.linalg.norm(ub_full.reshape(qb.shape[0], -1), dim=1)
                loss_u = (du.pow(2).sum(dim=1) / ((tn + u_floor) ** 2)).mean() + 0.5 * du.pow(2).mean() / disp_sc_sq

                loss = loss_b + loss_e + loss_u
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                scheduler.step()
                losses.append(float(loss.item()))

            if epoch == 1 or epoch % 20 == 0 or epoch == EPOCHS:
                b_rel, e_rel, u_rel, _ = evaluate_split(model, data, data["va_idx"], device)
                score = e_rel + u_rel
                if score < best_val:
                    best_val = score
                    torch.save(model.state_dict(), best_ckpt_path)
                print(
                    f"Epoch {epoch:3d}/{EPOCHS} | Loss: {np.mean(losses):.6f} | "
                    f"Val Boundary L2: {b_rel * 100:.3f}% | Energy L2: {e_rel * 100:.2f}% | Field u L2: {u_rel * 100:.2f}%"
                )

        model.load_state_dict(torch.load(best_ckpt_path, map_location=device, weights_only=True))
    else:
        if not PRETRAINED_CKPT.is_file():
            print(f"Missing pretrained checkpoint: {PRETRAINED_CKPT}")
            print("Please download Hyperelastic_Contact_2D.pt into Checkpoints/PyTorch/ or set RUN_TRAINING = True.")
            sys.exit(1)
        model.load_state_dict(torch.load(PRETRAINED_CKPT, map_location=device, weights_only=True))
        print(f"Loaded pretrained checkpoint: {PRETRAINED_CKPT.name}")

    vb, ve, vu, _ = evaluate_split(model, data, data["va_idx"], device)
    tb, te, tu, test_u_pred = evaluate_split(model, data, data["te_idx"], device)
    print(f"Validation | Boundary Shape L2: {vb * 100:.3f}% | Strain Energy L2: {ve * 100:.2f}% | Interior Field u L2: {vu * 100:.2f}%")
    print(f"Test       | Boundary Shape L2: {tb * 100:.3f}% | Strain Energy L2: {te * 100:.2f}% | Interior Field u L2: {tu * 100:.2f}%")

    fig_path = OUTPUT_DIR / "prediction_preview.png"
    plot_ring_preview(data, data["te_idx"], test_u_pred, fig_path)
    print(f"Saved prediction preview to {fig_path}")


if __name__ == "__main__":
    main()
