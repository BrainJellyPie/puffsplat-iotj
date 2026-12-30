"""Renderer against the closed form of a steady plume, conservation of mass, and derivatives (Section S-I-B)."""
import math

import numpy as np
import torch

from puffsplat.renderer import PPM, SPREAD0, render

SPEED, DISTANCE, CH, CV, HEIGHT = 3.0, 60.0, 0.15, 0.10, 2.0

if __name__ == "__main__":
    T = 60
    wind = torch.zeros(T, 2)
    wind[:, 0] = SPEED
    P = dict(UV=wind, S=torch.tensor([[0.0, 0.0, HEIGHT]]), R=torch.zeros(1, 1, 3), cy=torch.full((T,), CH), cz=torch.full((T,), CV))
    y, z = np.linspace(-60, 60, 61), np.arange(120) * 0.5 + 0.25
    yy, zz = (x.ravel() for x in np.meshgrid(y, z))
    plane = torch.tensor(np.stack([np.full(yy.size, DISTANCE), yy, zz], 1), dtype=torch.float32)[:, None]
    c = render(P, torch.tensor([50]), R=plane)[0, 0].double().numpy()
    sh, sv = CH * DISTANCE + SPREAD0[0], CV * DISTANCE + SPREAD0[1]
    plume = PPM / (2 * math.pi * SPEED * sh * sv) * np.exp(-yy ** 2 / 2 / sh ** 2)
    plume = plume * (np.exp(-(zz - HEIGHT) ** 2 / 2 / sv ** 2) + np.exp(-(zz + HEIGHT) ** 2 / 2 / sv ** 2))
    flux = c.sum() * (y[1] - y[0]) * (z[1] - z[0]) * SPEED / PPM
    print(f"ratio of the maxima {c.max() / plume.max():.3f}, correlation {np.corrcoef(c, plume)[0, 1]:.4f}, flux {flux:.3f} g/s for 1 g/s")

    point, step = torch.tensor([[[60.0, 6.0, 2.0]]]), 0.02

    def reading(u):
        return render(P, torch.tensor([50]), R=point, wind=u)[0, 0, 0]
    u = wind.clone().requires_grad_(True)
    reading(u).backward()
    side = torch.tensor([0.0, step])
    difference = (reading(wind + side) - reading(wind - side)).item() / (2 * step)
    print(f"derivative with respect to the wind: automatic {u.grad[:, 1].sum().item():.4f}, finite difference {difference:.4f}")
