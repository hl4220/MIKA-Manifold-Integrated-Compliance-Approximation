<p align="center">
  <img src="assets/logo.png" alt="MIKA logo" width="680">
</p>

# MIKA: Manifold-Integrated Compliance Approximation

**A Compliance Neural Operator for Continuum Solid Mechanics** — learning body-intrinsic compliance manifolds and evaluating nonlocal force-to-response interactions through analytical Ricker-wavelet spectral kernels across arbitrary 2D and 3D geometries.

## Overview

In continuum solid mechanics, classical Green's-function theory expresses structural response through nonlocal compliance integrals, yet closed-form Green's kernels exist only on idealized domains and break down in the presence of perforations, finite rotations, moving supports, contact, crack branching, plasticity, or unsteady structural dynamics. **Manifold-integrated Compliance Approximation (MIKA)** replaces Euclidean distance with learned manifold charts tailored to a solid body's geometry and boundary conditions, and factorizes the resulting signed oscillatory Ricker compliance kernel into linear-complexity Gauss–Hermite spectral projections without mesh-graph message passing.

This repository provides two complementary, self-contained implementations across all seven benchmark problems in the paper:

- **[`JAX/`](JAX) — Complete Mechanics & Numerical Coupling Suite**: Full operator training, pretrained inference, variable-support Schur boundary coupling, closed-loop elastoplastic rollouts, and pure-GPU decoupled $\mathbf{J}^T\mathbf{J}$ Gauss–Newton Cholesky multi-body contact assembly.
- **[`PyTorch/`](PyTorch) — Pure Deep-Learning Operator Suite**: Clean `torch.nn.Module` neural-operator architectures, `DataLoader` training loops, and pretrained `.pt` inference scripts across all seven problems, isolating the core neural-operator forward and training pipelines from numerical mechanics solvers.

---

## Core Compliance Operator

Instead of passing concatenated nodal coordinates and loads through generic nonlinear layers, MIKA directly approximates the continuum compliance operator that integrates applied actions into structural responses. Source coordinates $x_i^F$ and field query coordinates $x_j^S$ enter continuous coordinate networks while applied forces $\mathbf{F}_i$ pass through a force projection. In compact form, the structural response $\mathbf{u}(x^S)$ at any field point $x^S \in \Omega$ is written as

$$
\mathbf{u}(x^S) = \Psi_0\left( \sum_{i=1}^{N_F} \Gamma\left( \frac{\lVert M_S(x^S) - M_F(x_i^F) \rVert}{\ell} \right) \Phi_0(\mathbf{F}_i) \right)
$$

where $\ell$ sets the characteristic interaction length, $\Gamma(\cdot)$ is a prescribed analytical wavelet Green's kernel on the manifold, and $\Phi_0$ and $\Psi_0$ denote linear or nonlinear force and response mappings. Depending on the physical interaction, source and field points map either onto a single shared manifold ($M_F = M_S = M$) defining a symmetric pairwise distance, or onto dual force and structure manifolds ($M_F, M_S$) whose cross-manifold distance lifts zero colocated self-distance to capture support-dependent directional compliance. Because $\Gamma(\cdot)$ has an explicit analytical form, Gauss–Hermite spectral factorization decouples force integration over $x_i^F$ from field evaluation at $x^S$ in $\mathcal{O}(N_F + N_S)$ linear time.

<p align="center">
  <img src="assets/mika_core_architecture.png" alt="Core MIKA compliance operator architecture" width="98%">
</p>

---

## Mechanics Walkthrough & Code Guide

### 1. Static Equilibrium Across Arbitrary Topologies and Moving Supports

On static continuum bodies, MIKA learns dual source–query compliance manifolds directly over unstructured point clouds, mapping concentrated or distributed boundary tractions to full-field displacements across 2D perforated frames, 3D perforated cubes, and 3D thick-walled hyperelastic half-cylinders undergoing finite rotations. When clamped Dirichlet support patches move to new locations at test time, no network retraining is required: enforcing zero-displacement constraints on the learned compliance operator via a single-pass boundary Schur complement directly yields the equilibrium field under arbitrary unseen supports.

<p align="center">
  <img src="assets/static_3d_equilibrium.png" alt="3D perforated cube and hyperelastic half-cylinder under fixed and moving Schur supports" width="96%">
</p>

- **2D perforated linear frame**: [`JAX/Linear_Frame_2D/train.py`](JAX/Linear_Frame_2D/train.py) · [`PyTorch/Linear_Frame_2D/train.py`](PyTorch/Linear_Frame_2D/train.py)
- **3D perforated cube** *(fixed & moving Schur supports)*: [`JAX/Linear_Cube_3D/train_fixed.py`](JAX/Linear_Cube_3D/train_fixed.py), [`train_schur.py`](JAX/Linear_Cube_3D/train_schur.py) · [`PyTorch/Linear_Cube_3D/train.py`](PyTorch/Linear_Cube_3D/train.py)
- **3D finite-deformation hyperelastic half-cylinder** *(fixed & moving Schur supports)*: [`JAX/Nonlinear_Shell_3D/train_fixed.py`](JAX/Nonlinear_Shell_3D/train_fixed.py), [`train_schur.py`](JAX/Nonlinear_Shell_3D/train_schur.py) · [`PyTorch/Nonlinear_Shell_3D/train.py`](PyTorch/Nonlinear_Shell_3D/train.py)

---

### 2. Irreversible Material Evolution: Brittle Fracture and Elastoplasticity

Beyond reversible elasticity, MIKA extends naturally to irreversible material evolution and path-dependent internal states. Conditioning the compliance manifold charts on biaxial boundary displacements captures abrupt Griffith crack nucleation, curved propagation, and symmetric pitchfork branching in double-edge-notched plates. For history-dependent $J_2$ elastoplasticity, coupling a dual-manifold elastic trial operator with a single-manifold plastic return-and-redistribution operator tracks 20-step closed-loop yielding and plastic-hinge spreading across clamped $\Omega$-arches.

<p align="center">
  <img src="assets/inelastic_evolution_row.gif" alt="Phase-field brittle fracture branching and closed-loop Omega-arch PEEQ elastoplasticity" width="78%">
</p>

- **2D phase-field brittle fracture**: [`JAX/Brittle_Fracture_2D/train.py`](JAX/Brittle_Fracture_2D/train.py) · [`PyTorch/Brittle_Fracture_2D/train.py`](PyTorch/Brittle_Fracture_2D/train.py)
- **2D closed-loop $\Omega$-arch elastoplasticity**: [`JAX/Arch_Elastoplasticity_2D/train.py`](JAX/Arch_Elastoplasticity_2D/train.py) · [`PyTorch/Arch_Elastoplasticity_2D/train.py`](PyTorch/Arch_Elastoplasticity_2D/train.py)

---

### 3. Composable Multi-Body Hyperelastic Contact

Training MIKA once on an isolated hyperelastic ring turns a continuum solid into a reusable, differentiable compliance-and-energy super-element that predicts both full-field interior deformation and scalar strain energy with exact analytical Gauss–Newton stiffness. Without any multi-body retraining, arbitrary numbers and geometries of rings can be assembled on GPU through boundary contact potentials—capturing asymmetric two-ring snap-through buckling in an $18^\circ$ sloped channel as well as 50% large-deformation cellular crushing of 20 single-shape and 20 mixed-shape (square, circular, and triangular) rings.

<p align="center">
  <img src="assets/contact_multibody_row.gif" alt="Two-ring sloped-channel snap-buckling and 20-ring single-shape and multi-shape cellular compression" width="98%">
</p>

- **Single-ring compliance & energy super-element**: [`JAX/Hyperelastic_Contact_2D/train.py`](JAX/Hyperelastic_Contact_2D/train.py) · [`PyTorch/Hyperelastic_Contact_2D/train.py`](PyTorch/Hyperelastic_Contact_2D/train.py)
- **Multi-ring GPU contact assembly** *(2-ring sloped buckling & 20-ring homogeneous square-ring compression)*: [`JAX/Hyperelastic_Contact_2D/contact_solver.py`](JAX/Hyperelastic_Contact_2D/contact_solver.py)

---

### 4. Causal Spatiotemporal Structural Dynamics

To model transient wave and vibration phenomena, MIKA combines its spatial compliance manifold kernel with strictly causal damped-oscillator Duhamel temporal convolution kernels. Applied to a 3D swept airliner wing-box comprising upper and lower skins, twin spars, and 16 spanwise ribs under unsteady aerodynamic pressure fields, the spatiotemporal operator predicts full-field transient bending oscillations and wing-root shell strain concentrations while guaranteeing zero pre-arrival response by construction.

<p align="center">
  <img src="assets/wing_dynamics_3d.gif" alt="3D swept wing-box spatiotemporal dynamics" width="760">
</p>

- **3D swept wing-box spatiotemporal dynamics**: [`JAX/Wing_Dynamics_3D/train.py`](JAX/Wing_Dynamics_3D/train.py) · [`PyTorch/Wing_Dynamics_3D/train.py`](PyTorch/Wing_Dynamics_3D/train.py)

---

## Repository Structure

```text
.
├── JAX/
│   ├── Linear_Frame_2D/
│   ├── Linear_Cube_3D/
│   ├── Nonlinear_Shell_3D/
│   ├── Brittle_Fracture_2D/
│   ├── Arch_Elastoplasticity_2D/
│   ├── Hyperelastic_Contact_2D/
│   └── Wing_Dynamics_3D/
├── PyTorch/
│   ├── Linear_Frame_2D/
│   ├── Linear_Cube_3D/
│   ├── Nonlinear_Shell_3D/
│   ├── Brittle_Fracture_2D/
│   ├── Arch_Elastoplasticity_2D/
│   ├── Hyperelastic_Contact_2D/
│   └── Wing_Dynamics_3D/
├── Datasets/
└── Checkpoints/
    ├── JAX/
    └── PyTorch/
```

`JAX/` contains the complete JAX implementations, including variable-support Schur boundary solvers and multi-body contact assembly.

`PyTorch/` contains pure deep-learning (`model.py` + `train.py`) neural-operator implementations for all seven problems.

Please see the README files inside [`JAX/`](JAX/README.md), [`PyTorch/`](PyTorch/README.md), [`Datasets/`](Datasets/README.md), and [`Checkpoints/`](Checkpoints/README.md) for folder-specific instructions.

## Checkpoints and Data

Pretrained checkpoints and packed `.npz` datasets are not included directly in this GitHub repository because of file-size limits.

They can be downloaded from Google Drive:

[https://drive.google.com/drive/folders/1K7LmHOIRxnIJukWOl29nOWY85ZhDcEje?usp=sharing](https://drive.google.com/drive/folders/1K7LmHOIRxnIJukWOl29nOWY85ZhDcEje?usp=sharing)

They are also archived on Zenodo:

[https://doi.org/10.5281/zenodo.25141499](https://doi.org/10.5281/zenodo.25141499)

The data/checkpoint archive contains:

- `Datasets`: single-file, pickle-free `.npz` datasets for all seven benchmark problems (from the lightweight `88.7 MB` `Linear_Frame_2D.npz` quick-start dataset up to the `41.18 GB` `Wing_Dynamics_3D.npz` unsteady aeroelastic shell dataset).
- `Checkpoints/JAX`: pretrained `.npz` parameter checkpoints for all nine JAX models.
- `Checkpoints/PyTorch`: pretrained `.pt` `state_dict` checkpoints for all seven PyTorch models.

After downloading, place the files directly into the pre-created folders (when downloading from Zenodo, extracting `Checkpoints.zip` at the repository root populates `Checkpoints/JAX/` and `Checkpoints/PyTorch/` automatically, and running `cat Wing_Dynamics_3D.npz.part* > Datasets/Wing_Dynamics_3D.npz` reassembles the 41.18 GB wing-box dataset; Google Drive hosts the single unsplit file directly):

```text
Datasets/
Checkpoints/JAX/
Checkpoints/PyTorch/
```

No file paths need to be modified in any script.

## Main Requirements

The JAX suite was tested with:

```text
Python 3.11+
JAX 0.4.30+ (CUDA 12 build recommended)
NumPy 1.26+ / 2.0+
SciPy 1.13+
Matplotlib 3.8+
tqdm 4.66+
```

The PyTorch suite was tested with:

```text
Python 3.11+
PyTorch 2.4+ (CUDA build recommended)
NumPy 1.26+ / 2.0+
Matplotlib 3.8+
tqdm 4.66+
```

## Quick Start

The easiest way to get started is to run the lightweight 2D perforated square-frame problem (`Linear_Frame_2D`).

By default, every `train*.py` script sets `RUN_TRAINING = False`, which loads the pretrained checkpoint from `Checkpoints/`, evaluates validation and test relative $L_2$ errors, and saves a deformed field comparison figure to `outputs/prediction_preview.png`.

Run in JAX:

```bash
cd JAX/Linear_Frame_2D
python train.py
```

Run in PyTorch:

```bash
cd PyTorch/Linear_Frame_2D
python train.py
```

Run multi-ring hyperelastic contact assembly (2-ring $18^\circ$ sloped-channel snap-through buckling and 20-ring homogeneous square-ring 50% cellular compression) in JAX:

```bash
cd JAX/Hyperelastic_Contact_2D
python contact_solver.py
```

To train any model from scratch instead of evaluating the pretrained checkpoint, set `RUN_TRAINING = True` at the top of the corresponding `train*.py` script:

```python
RUN_TRAINING = True
```

Newly trained weights are written to a local `checkpoints_trained/` folder inside the problem directory so downloaded files in `Checkpoints/` are never overwritten.

## Authors

Haolin Li, Chuanjie Cui, Yuyang Miao, Jinshuai Bai, Yuantong Gu, and Weiqiu Chen

## Citation

If you find this code useful in your research, please cite:

```bibtex
@article{li2026mika,
  title   = {A Compliance Neural Operator for Continuum Solid Mechanics},
  author  = {Li, Haolin and Cui, Chuanjie and Miao, Yuyang and Bai, Jinshuai and Gu, Yuantong and Chen, Weiqiu},
  year    = {2026}
}
```
