"""Twin centralized critics and the shared graph actor."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .settings import C

N, D = C["turbines"], 64
STATE = N * D + 1


def packed(x, clock):
    return torch.cat((x.flatten(1), clock.reshape(-1, 1)), dim=1)


def network(n_in, n_out):
    width = C["hidden"]
    return nn.Sequential(
        nn.Linear(n_in, width),
        nn.ReLU(),
        nn.Linear(width, width),
        nn.ReLU(),
        nn.Linear(width, n_out),
    )


def log_density(z, mean, log_std):
    normal = (
        -0.5 * (((z - mean) * (-log_std).exp()).square() + math.log(2 * math.pi))
        - log_std
    )
    jacobian = 2 * (math.log(2.0) - z - F.softplus(-2 * z))
    return (normal - jacobian).sum(-1)


class TwinQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = network(STATE + N, 1)
        self.second = network(STATE + N, 1)

    def forward(self, x, t, a):
        joint = torch.cat((packed(x, t), a), dim=-1)
        return self.first(joint).squeeze(-1), self.second(joint).squeeze(-1)


class SharedActor(nn.Module):
    def __init__(self):
        super().__init__()
        # Every agent receives the same approved panel, with its own node first.
        self.register_buffer(
            "node_order", (torch.arange(N)[:, None] + torch.arange(N)[None, :]) % N
        )
        self.policy = network(N * D + 1 + 8, 2)
        self.message = nn.Sequential(nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, 8))
        self.score = nn.Linear(8, 1)
        # Inert scalar retained for exact compatibility with the frozen actor arrays.
        self.beta = nn.Parameter(torch.zeros(()))

    def permission(self, x):
        xy = x[:, :, -2:] * 16
        distance = (xy[:, :, None, :] - xy[:, None, :, :]).square().sum(-1)
        return distance <= C["permitted_neighbor_radius_D"] ** 2

    def local_inputs(self, x):
        permitted = self.permission(x)
        own = torch.eye(N, device=x.device, dtype=torch.bool)[None, :, :, None]
        released = x.clone()
        # Every neighbor message uses arrays available at the released tick.
        released[..., 56] = x[..., 4]
        released[..., 57] = x[..., 5]
        released[..., 58:62] = 0
        message = torch.where(own, x[:, None], released[:, None])
        message = torch.where(permitted[..., None], message, torch.zeros_like(message))
        order = self.node_order[None, :, :, None].expand(len(x), -1, -1, D)
        return message.gather(2, order).flatten(2)

    def transport(self, x):
        hist = x[:, :, :56].reshape(len(x), N, 7, 8)
        rotor = C["diameter_m"]
        xy = x[:, :, -2:] * (16 * rotor)
        vec = xy[:, :, None, :] - xy[:, None, :, :]
        sine, cosine = x[:, :, 0], x[:, :, 1]
        along = vec[..., 0] * cosine[:, None, :] + vec[..., 1] * sine[:, None, :]
        cross = -vec[..., 0] * sine[:, None, :] + vec[..., 1] * cosine[:, None, :]
        enc = self.message(hist)
        raw = self.score(enc).squeeze(-1)[:, None]
        width = (0.6 + 0.08 * along.abs() / rotor) * rotor
        overlap = torch.exp(-0.5 * (cross / width).square())
        causal = torch.sigmoid(along / rotor) * overlap
        raw = raw + torch.log(causal.clamp_min(1e-8))[..., None]
        diag = torch.eye(N, dtype=torch.bool, device=x.device)[None, :, :, None]
        valid = (hist[..., 7] > 0)[:, None] & (~diag)
        valid = valid & self.permission(x)[..., None]
        raw = torch.where(valid, raw, -1e9)
        weights = raw.flatten(2).softmax(-1).reshape_as(raw) * valid
        out = torch.einsum("bijk,bjkd->bid", weights, enc)
        return out

    def encode(self, x, t):
        inputs = self.local_inputs(x)
        clock = t[:, None, None].expand(-1, N, 1)
        values = [inputs, clock, self.transport(x)]
        h = torch.cat(values, -1)
        for index in range(len(self.policy) - 1):
            h = self.policy[index](h)
        return h

    def normal(self, x, t):
        mean, logstd = self.policy[-1](self.encode(x, t)).unbind(-1)
        return mean, logstd.clamp(-5.0, 2.0)

    def draw(self, x, t, generator=None, deterministic=False):
        m, s = self.normal(x, t)
        if deterministic:
            return m.tanh(), None, m
        z = m + s.exp() * torch.randn(
            m.shape, device=m.device, dtype=m.dtype, generator=generator
        )
        return z.tanh(), log_density(z, m, s), z
