# Pretrained Checkpoints

Place the downloaded pretrained checkpoint files into the `JAX/` and `PyTorch/` subfolders below.

- All JAX checkpoints (`Checkpoints/JAX/*.npz`) are pickle-free named-key NumPy archives (`allow_pickle=False`).
- All PyTorch checkpoints (`Checkpoints/PyTorch/*.pt`) are standard PyTorch `state_dict` files loaded with `weights_only=True`.

## Expected Layout

```text
Checkpoints/
├── JAX/
│   ├── Linear_Frame_2D.npz             #  0.66 MB (  176,448 params)
│   ├── Linear_Cube_3D_fixed.npz        #  1.35 MB (  362,688 params)
│   ├── Linear_Cube_3D_schur.npz        #  1.35 MB (  362,315 params)
│   ├── Nonlinear_Shell_3D_fixed.npz    #  1.86 MB (  497,155 params)
│   ├── Nonlinear_Shell_3D_schur.npz    #  6.08 MB (1,569,233 params)
│   ├── Brittle_Fracture_2D.npz         #  0.39 MB (  102,785 params)
│   ├── Arch_Elastoplasticity_2D.npz    #  0.95 MB (  253,692 params)
│   ├── Hyperelastic_Contact_2D.npz     #  8.80 MB (  531,533 params + ring basis)
│   └── Wing_Dynamics_3D.npz            #  2.22 MB (  598,016 params)
└── PyTorch/
    ├── Linear_Frame_2D.pt              #  0.71 MB (  176,448 params)
    ├── Linear_Cube_3D.pt               #  1.46 MB (  362,688 params)
    ├── Nonlinear_Shell_3D.pt           #  2.00 MB (  497,155 params)
    ├── Brittle_Fracture_2D.pt          #  0.42 MB (  102,785 params)
    ├── Arch_Elastoplasticity_2D.pt     #  1.03 MB (  253,692 params)
    ├── Hyperelastic_Contact_2D.pt      # 11.89 MB (  531,533 params + ring basis)
    └── Wing_Dynamics_3D.pt             #  2.41 MB (  598,016 params)
```
