# Solving the Poisson Equation with PINNs (DeepXDE + PyTorch)

Physics-Informed Neural Networks (PINNs) for the 1D and 2D Poisson equation, built with [DeepXDE](https://github.com/lululxvi/deepxde) on a PyTorch backend. Includes a raw-PyTorch implementation to show what the library does under the hood.

## Overview

The Poisson equation is

```
-Δu = f   in Ω
 u  = g   on ∂Ω
```

where `u` is the unknown function, `f` is a known source term, and `g` is the boundary value. A PINN approximates `u` with a neural network `u_θ(x)` and trains it with **no labelled solution data**. Instead, it minimizes:

```
Loss = mean( (-Δu_θ(x_i) - f(x_i))² )   <- PDE residual at interior collocation points
     + mean( (u_θ(x_j) - g(x_j))² )     <- boundary loss at boundary points
```

Derivatives are computed with automatic differentiation, so no mesh is needed.

## Problems Solved

| Case | Equation | Domain | Exact solution |
|---|---|---|---|
| 1D | `-u'' = π² sin(πx)` | `[0, 1]` | `u = sin(πx)` |
| 2D | `-Δu = 2π² sin(πx) sin(πy)` | `[0, 1]²` | `u = sin(πx) sin(πy)` |

Both use Dirichlet boundary conditions `u = 0`. The exact solutions are used only to compute the error metric, never for training.

## Project Structure

```
pinn-poisson/
├── README.md
├── requirements.txt
├── poisson_1d.py                    # 1D Poisson with DeepXDE
├── poisson_2d.py                    # 2D Poisson with DeepXDE
├── poisson_2d_hard_constraint.py    # 2D with boundary built into the network
├── poisson_1d_raw_pytorch.py        # 1D from scratch, no DeepXDE
└── results/                         # saved plots
```

Remove any files you have not added yet.

## Installation

```bash
git clone https://github.com/<your-username>/pinn-poisson.git
cd pinn-poisson
pip install -r requirements.txt
```

`requirements.txt`:

```
deepxde
torch
numpy
matplotlib
```

Pin the versions you used (for example `deepxde==x.y.z`), since the DeepXDE API has changed between releases.

## Usage

Each script is standalone:

```bash
python poisson_1d.py
python poisson_2d.py
python poisson_2d_hard_constraint.py
python poisson_1d_raw_pytorch.py
```

The scripts set the backend at the top, before importing DeepXDE:

```python
import os
os.environ["DDE_BACKEND"] = "pytorch"
```

## Method

1. **Geometry**: `dde.geometry.Interval` / `dde.geometry.Rectangle` defines the domain and samples points.
2. **Collocation points**: random interior points where the PDE residual is enforced, plus boundary points where the boundary condition is enforced.
3. **Network**: fully connected, `tanh` activation (smooth, so second derivatives are non-zero), Glorot uniform initialization.
4. **PDE residual**: second derivatives via `dde.grad.hessian`.
5. **Boundary condition**: `dde.icbc.DirichletBC`, or a hard constraint using `apply_output_transform`.
6. **Training**: Adam first, then L-BFGS to polish.

### Hard constraint

For `u = 0` on the unit square, the network output is multiplied by `x(1-x)y(1-y)`, which is zero on all four edges. The boundary condition is then satisfied exactly and the optimizer only has to satisfy the PDE.

## Results

Fill in after running.

| Case | Network | Optimizer | L2 relative error |
|---|---|---|---|
| 1D | `[1, 50, 50, 50, 1]` | Adam + L-BFGS | `<value>` |
| 2D | `[2, 64, 64, 64, 64, 1]` | Adam + L-BFGS | `<value>` |
| 2D (hard constraint) | `[2, 64, 64, 64, 64, 1]` | Adam + L-BFGS | `<value>` |

Plots (loss curves and predicted vs. exact solution):

```
![1D result](results/poisson_1d.png)
![2D result](results/poisson_2d.png)
```

## Key Concepts

- **Collocation points**: inputs where the equation is checked. They have no labels.
- **Residual loss**: how badly the PDE is violated at the interior points.
- **Boundary loss**: how far the output is from `g` on the boundary.
- **L2 relative error**: `||u_θ - u_exact|| / ||u_exact||`, a monitoring metric that does not affect training.

## Tips and Known Issues

- Use `tanh` or other smooth activations. ReLU has zero second derivative.
- If the boundary is not satisfied, increase its weight: `model.compile(..., loss_weights=[1, 10])`, where the order is `[PDE, BC]`.
- Resample points during training with `dde.callbacks.PDEPointResampler(period=1000)`.
- Older DeepXDE versions use `dde.DirichletBC` and `epochs=`. Newer versions use `dde.icbc.DirichletBC` and `iterations=`.
- PINNs can struggle with high-frequency solutions. Fourier features or adaptive sampling can help.

## Possible Extensions

- Higher-frequency source terms such as `sin(4πx)`
- Neumann and mixed boundary conditions (`dde.icbc.NeumannBC`)
- Non-rectangular domains (`Disk`, `Polygon`)
- Inverse problems (learning an unknown source or coefficient from data)

## References

- Raissi, Perdikaris, Karniadakis. *Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations.* Journal of Computational Physics, 2019.
- Lu, Meng, Mao, Karniadakis. *DeepXDE: A deep learning library for solving differential equations.* SIAM Review, 2021.
- DeepXDE documentation: https://deepxde.readthedocs.io

## License

MIT
