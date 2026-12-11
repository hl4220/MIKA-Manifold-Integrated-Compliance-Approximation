# PyTorch Suite (Pure Deep-Learning Operators)

This folder contains clean, idiomatic PyTorch (`torch.nn.Module`) implementations of the MIKA neural operators across all seven benchmark problems. Each problem directory consists strictly of two files (`model.py` and `train.py`) focusing on the pure deep-learning operator architecture, training loop, and pretrained inference, without numerical front/back-end mechanics solvers (such as Schur boundary linear algebra or multi-body Gauss-Newton contact assembly, which are provided in `../JAX/`).

## Folder Structure

```text
PyTorch/
├── Linear_Frame_2D/
│   ├── model.py                # 2D dual-manifold Ricker MIKA compliance nn.Module (176,448 params)
│   └── train.py                # Pretrained evaluation and Adam/CosineAnnealingLR training
├── Linear_Cube_3D/
│   ├── model.py                # 3D dual-manifold Ricker MIKA compliance nn.Module (362,688 params)
│   └── train.py                # Pretrained evaluation and training
├── Nonlinear_Shell_3D/
│   ├── model.py                # 3D finite-deformation half-cylinder dual-manifold Ricker MIKA nn.Module (497,155 params)
│   └── train.py                # Pretrained evaluation and training
├── Brittle_Fracture_2D/
│   ├── model.py                # Action-conditioned 2D dual-manifold Ricker damage nn.Module (102,785 params)
│   └── train.py                # Crack-field evaluation and training
├── Arch_Elastoplasticity_2D/
│   ├── model.py                # 2D dual-trial + MLS return + single-manifold eigenstrain nn.Module (253,692 params)
│   └── train.py                # Closed-loop trajectory evaluation and training
├── Hyperelastic_Contact_2D/
│   ├── model.py                # Single-ring boundary-energy & interior-field nn.Module (531,533 params)
│   └── train.py                # Single-ring forward (u_b, energy, u_full) evaluation and training
└── Wing_Dynamics_3D/
    ├── model.py                # 3D causal damped-oscillator Duhamel spatiotemporal MIKA nn.Module (598,016 params)
    └── train.py                # Unsteady wing dynamics evaluation, causality audit, and training
```

## Required Data and Pretrained Checkpoints

Place the `.npz` datasets in `../Datasets/` and the pretrained `.pt` checkpoints in `../Checkpoints/PyTorch/`:

```text
Datasets/
├── Linear_Frame_2D.npz
├── Linear_Cube_3D_fixed.npz
├── Nonlinear_Shell_3D_fixed.npz
├── Brittle_Fracture_2D.npz
├── Arch_Elastoplasticity_2D.npz
├── Hyperelastic_Contact_2D.npz
└── Wing_Dynamics_3D.npz

Checkpoints/PyTorch/
├── Linear_Frame_2D.pt
├── Linear_Cube_3D.pt
├── Nonlinear_Shell_3D.pt
├── Brittle_Fracture_2D.pt
├── Arch_Elastoplasticity_2D.pt
├── Hyperelastic_Contact_2D.pt
└── Wing_Dynamics_3D.pt
```

All `.pt` checkpoints are standard `state_dict` files loaded safely with `weights_only=True` and reproduce the exact same metrics as their JAX counterparts.

## Running Evaluation and Training

By default, `RUN_TRAINING = False` at the top of each `train.py` loads the pretrained `.pt` checkpoint, prints validation/test metrics, and writes `outputs/prediction_preview.png`. Flipping `RUN_TRAINING = True` runs a streamlined single-GPU pure deep-learning training loop from scratch and saves the best weights to `checkpoints_trained/best_model.pt` (for `Hyperelastic_Contact_2D`, 3-stage $D_4$ + Hutchinson tangent-stiffness supervision and multi-ring contact assembly are provided in `../JAX/Hyperelastic_Contact_2D/`).

```bash
cd PyTorch/Linear_Frame_2D
python train.py
```

Run any of the remaining six problems identically from its own folder (`Linear_Cube_3D`, `Nonlinear_Shell_3D`, `Brittle_Fracture_2D`, `Arch_Elastoplasticity_2D`, `Hyperelastic_Contact_2D`, or `Wing_Dynamics_3D`).
