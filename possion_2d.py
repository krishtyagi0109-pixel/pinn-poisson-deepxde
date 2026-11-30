import torch

import matplotlib.pyplot as plt

import deepxde as dde

import numpy as np

import os
os.environ["DDE_BACKEND"] = "pytorch"

def fn(x,y):
    return np.pi**2*torch.sin(np.pi*x)*torch.sin(np.pi*y)
  
def pde(x,y):
    du_xx = dde.grad.hessian(y, x, i=0, j=0)
    du_yy = dde.grad.hessian(y, x, i=1, j=1)
    f = 2*np.pi**2*torch.sin(np.pi*x[:, 0:1])*torch.sin(np.pi*x[:,1:2])
    return -du_xx -du_yy -f


def on_boundary(x,on_b):
    return on_b


def exact(x):
    return np.sin(np.pi*x[:, 0:1])*np.sin(np.pi*x[:,1:2])
  
geom = dde.geometry.Rectangle([0,0],[1,1])

bc = dde.icbc.DirichletBC(geom ,lambda x: 0, on_boundary)

data = dde.data.PDE(
    geom,
    pde,
    bc,
    num_domain = 1600,
    num_boundary = 400,
    solution = exact,
    num_test = 1000
)


net  = dde.nn.FNN([2] + [64*4] + [1], "tanh", "Glorot uniform")

model = dde.Model(data,net)

model.compile("adam", lr = 1e-3, metrics = ["l2 relative error"])
losshistory, train_state = model.train(iterations = 15000)


model.compile("L-BFGS")
losshistory, train_state = model.train()


os.makedirs("results", exist_ok=True)
dde.saveplot(losshistory, train_state, issave=True, isplot=False,
     output_dir="results")

n = 100
xs = np.linspace(0, 1, n)
ys = np.linspace(0, 1, n)
X, Y = np.meshgrid(xs, ys)
pts = np.stack([X.ravel(), Y.ravel()], axis=1)


u_pred = model.predict(pts)
u_true = exact(pts)
l2_err = np.linalg.norm(u_pred - u_true) / np.linalg.norm(u_true)
print(f"Final L2 relative error: {l2_err:.3e}")


U_pred = u_pred.reshape(n, n)
U_true = u_true.reshape(n, n)
Err = np.abs(U_pred - U_true)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, data_, title in zip(
    axes,
    [U_pred, U_true, Err],
    ["PINN prediction", "Exact solution", "Absolute error"],
):
        im = ax.contourf(X, Y, data_, levels=50, cmap="viridis")
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal")
        fig.colorbar(im, ax=ax)
fig.suptitle(f"2D Poisson (L2 rel. error = {l2_err:.2e})")
fig.tight_layout()
fig.savefig("results/poisson_2d.png", dpi=150)
plt.show()
