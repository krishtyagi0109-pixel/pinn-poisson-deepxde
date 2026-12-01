import torch

import numpy as np

import torch.nn as nn

net = nn.Sequential(
    nn.Linear(1,50),nn.Tanh(),
    nn.Linear(50,50),nn.Tanh(),
    nn.Linear(50,50),nn.Tanh(),
    nn.Linear(50,1)
)

x_r = torch.rand(100,1,requires_grad=True)

x_b = torch.Tensor([[0.],[1.]])

def residual(x):
    u =net(x)
    u_x = torch.autograd.grad(u,x,torch.ones_like(u), create_graph = True)[0]
    u_xx = torch.autograd.grad(u_x,x,torch.ones_like(u_x), create_graph = True)[0]
    return -u_xx  -np.pi**2*torch.sin(np.pi*x)

opt = torch.optim.Adam(net.parameters(), lr = 1e-3)

epochs = 10000


for i in range(epochs):
    opt.zero_grad()
    loss_pe = residual(x_r).pow(2).mean()
    loss_bc = (net(x_b)-0).pow(2).mean()
    loss = loss_pe + loss_bc
    loss.backward()
    opt.step()

    if i%1000 == 0:
        print(i,loss.item())
