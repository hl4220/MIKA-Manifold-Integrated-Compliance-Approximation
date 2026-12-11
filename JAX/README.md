# JAX Suite (Complete Mechanics & Numerical Coupling)

This folder contains the complete JAX implementations of MIKA across all seven benchmark problems in the paper, including pure neural-operator training and inference, variable-support Schur boundary-value solvers, closed-loop elastoplastic hysteresis rollouts, and pure-GPU decoupled $\mathbf{J}^T\mathbf{J}$ Gauss-Newton Cholesky multi-body contact assembly.

## Folder Structure

```text
JAX/
├── Linear_Frame_2D/
│   ├── model.py                # 2D dual-manifold Ricker MIKA compliance operator (176,448 params)
│   └── train.py                # Pretrained evaluation and training from scratch
├── Linear_Cube_3D/
│   ├── model.py                # 3D fixed-support MIKA & variable-support Vector-Ricker Schur-MIKA
│   ├── train_fixed.py          # Fixed-support evaluation and training
│   └── train_schur.py          # Variable-support Schur-complement evaluation and training
├── Nonlinear_Shell_3D/
│   ├── model.py                # 3D finite-deformation half-cylinder MIKA & single-pass nonlinear Schur-MIKA
│   ├── train_fixed.py          # Fixed-support nonlinear half-cylinder evaluation and training
│   └── train_schur.py          # Variable-support nonlinear Schur half-cylinder evaluation and training
├── Brittle_Fracture_2D/
│   ├── model.py                # Action-conditioned 2D dual-manifold Ricker damage operator
│   └── train.py                # Crack-trajectory evaluation and training
├── Arch_Elastoplasticity_2D/
│   ├── model.py                # Dual-manifold trial + MLS return + single-manifold eigenstrain operator
│   └── train.py                # 20-step closed-loop elastoplastic rollout evaluation and training
├── Hyperelastic_Contact_2D/
│   ├── model.py                # Boundary manifold decoder, single-manifold 1D-Ricker J^T J potential, and interior field operator (531,533 params)
│   ├── train.py                # Single-ring evaluation and 3-stage D4/Hutchinson-stiffness training from scratch
│   └── contact_solver.py       # Pure-GPU 2-ring sloped buckling & 20-ring homogeneous square-ring 50% compression solver
└── Wing_Dynamics_3D/
    ├── model.py                # 3D causal damped-oscillator Duhamel spatiotemporal MIKA shell operator
    └── train.py                # Unsteady wing dynamics evaluation, causality audit, and training
```

## Required Data and Pretrained Checkpoints

Download the required `.npz` datasets into `../Datasets/` and the JAX `.npz` checkpoints into `../Checkpoints/JAX/`:

```text
Datasets/
├── Linear_Frame_2D.npz
├── Linear_Cube_3D_fixed.npz
├── Linear_Cube_3D_schur.npz
├── Nonlinear_Shell_3D_fixed.npz
├── Nonlinear_Shell_3D_schur.npz
├── Brittle_Fracture_2D.npz
├── Arch_Elastoplasticity_2D.npz
├── Hyperelastic_Contact_2D.npz
└── Wing_Dynamics_3D.npz

Checkpoints/JAX/
├── Linear_Frame_2D.npz
├── Linear_Cube_3D_fixed.npz
├── Linear_Cube_3D_schur.npz
├── Nonlinear_Shell_3D_fixed.npz
├── Nonlinear_Shell_3D_schur.npz
├── Brittle_Fracture_2D.npz
├── Arch_Elastoplasticity_2D.npz
├── Hyperelastic_Contact_2D.npz
└── Wing_Dynamics_3D.npz
```

All `.npz` files are strictly pickle-free (`allow_pickle=False`).

## Running Evaluation and Training

Every `train*.py` script defaults to `RUN_TRAINING = False` at the top of the file so running the script directly evaluates the exact pretrained paper checkpoint and saves a visual preview under `outputs*/prediction_preview.png`. To train a model from scratch, set `RUN_TRAINING = True` (which runs a streamlined single-GPU training loop and writes trained checkpoints to a local `checkpoints_trained*/` folder).

```bash
# 1. 2D perforated linear frame (Quick Start)
cd JAX/Linear_Frame_2D
python train.py

# 2. 3D perforated linear cube (fixed support & variable Schur support)
cd ../Linear_Cube_3D
python train_fixed.py
python train_schur.py

# 3. 3D nonlinear thick-walled half-cylinder (fixed support & variable Schur support)
cd ../Nonlinear_Shell_3D
python train_fixed.py
python train_schur.py

# 4. 2D biaxial phase-field brittle fracture
cd ../Brittle_Fracture_2D
python train.py

# 5. 2D history-dependent Omega-arch elastoplasticity
cd ../Arch_Elastoplasticity_2D
python train.py

# 6. 2D hyperelastic annulus super-element & multi-ring contact buckling
cd ../Hyperelastic_Contact_2D
python train.py
python contact_solver.py

# 7. 3D wing-box shell causal spatiotemporal dynamics
cd ../Wing_Dynamics_3D
python train.py
```
