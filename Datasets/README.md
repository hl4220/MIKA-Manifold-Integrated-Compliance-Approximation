# Datasets

Place the downloaded `.npz` dataset archives directly in this folder. Every dataset is packaged as a single, self-contained, pickle-free `.npz` file (`allow_pickle=False`). You only need to download the dataset(s) corresponding to the problem(s) you wish to run (if downloading `Wing_Dynamics_3D.npz` from Zenodo's multi-part archive, reassemble it via `cat Wing_Dynamics_3D.npz.part* > Datasets/Wing_Dynamics_3D.npz`; Google Drive provides the single unsplit file directly).

## Expected Layout

```text
Datasets/
├── Linear_Frame_2D.npz             #    88.7 MB | 2D perforated linear square frame (Quick Start)
├── Linear_Cube_3D_fixed.npz        #   600.8 MB | 3D perforated linear cube (fixed support)
├── Linear_Cube_3D_schur.npz        #   577.3 MB | 3D perforated linear cube (variable Schur support, JAX)
├── Nonlinear_Shell_3D_fixed.npz    #   172.0 MB | 3D nonlinear thick-walled half-cylinder (fixed support)
├── Nonlinear_Shell_3D_schur.npz    #   295.0 MB | 3D nonlinear thick-walled half-cylinder (variable Schur support, JAX)
├── Brittle_Fracture_2D.npz         #   784.3 MB | 2D biaxial phase-field brittle fracture trajectories
├── Arch_Elastoplasticity_2D.npz    #  1294.3 MB | 2D 20-step Omega-arch J2 elastoplasticity paths
├── Hyperelastic_Contact_2D.npz     #   450.4 MB | 2D hyperelastic square ring + 2-ring & 20-ring FEM references
└── Wing_Dynamics_3D.npz            #  41.18 GB  | 3D wing-box shell unsteady aeroelastic dynamics
```
