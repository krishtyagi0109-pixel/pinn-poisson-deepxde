import torch

import deepxde as dde

import numpy as np

import os
os.environ["DDE_BACKEND"] = "pytorch"


def fn(x):
    return np.pi**2*torch.sin(np.pi*x)

def pde(x,y):
    d2x_d2y = dde.grad.hessian(y,x)
    return -d2x_d2y - fn(x)
    

geom = dde.geometry.Interval(0,1)

def on_boundary(x,on_b):
    return on_b


bc  = dde.icbc.DirichletBC(geom, lambda x:0, on_boundary)


def exact(x):
    return np.sin(np.pi*x)


data = dde.data.PDE(
    geom, pde, bc,
    num_domain = 64,
    num_boundary = 2,
    solution = exact,
    num_test = 200
)

net = dde.nn.FNN([1]+[50]*3+[1], "tanh", "Glorot uniform")

model = dde.Model(data,net)

model.compile("adam", lr = 1e-3, metrics = ["l2 relative error"])

losshistory, train_state = model.train(iterations = 10000)

model.compile("L-BFGS")

x = geom.uniform_points(1000, boundary=True)
y_pred = model.predict(x)
y_true = exact(x)
print("L2 relative error:", dde.metrics.l2_relative_error(y_true, y_pred))

losshistory,train_state = model.train()
