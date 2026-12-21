"""Multi-agent soft actor-critic with a shared graph policy."""

import copy
import numpy as np
import torch
from torch.nn import functional as F
from .settings import C
from .model import SharedActor, TwinQ


class SAC:
    def __init__(self, init, device="cpu"):
        self.device = torch.device(device)
        torch.manual_seed(init)
        self.actor = SharedActor().to(self.device)
        self.q = TwinQ().to(self.device)
        self.target = copy.deepcopy(self.q).requires_grad_(False)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=C["lr"])
        self.opt_q = torch.optim.Adam(self.q.parameters(), lr=C["lr"])
        self.log_alpha = torch.tensor(
            np.log(C["initial_alpha"]),
            dtype=torch.float32,
            device=self.device,
            requires_grad=True,
        )
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=C["lr"])
        self.rng = torch.Generator(device=self.device).manual_seed(init + 197)
        self.updates = 0

    def update(self, replay):
        idx = torch.randint(
            len(replay["x"]), (C["batch_size"],), device=self.device, generator=self.rng
        )
        x, nx, a, r, terminal, t, nt = (
            replay[k][idx]
            for k in ("x", "next_x", "act", "reward", "terminal", "t", "next_t")
        )
        at = self.log_alpha.exp().detach()
        with torch.no_grad():
            na, nlp, _ = self.actor.draw(nx, nt, self.rng)
            next_q = torch.minimum(*self.target(nx, nt, na)) - at * nlp
            ref = r + (1 - terminal) * C["gamma"] * next_q
        q1, q2 = self.q(x, t, a)
        qloss = F.mse_loss(q1, ref) + F.mse_loss(q2, ref)
        self.opt_q.zero_grad(set_to_none=True)
        qloss.backward()
        qgrad = torch.nn.utils.clip_grad_norm_(
            self.q.parameters(), float("inf"), error_if_nonfinite=True
        )
        self.opt_q.step()

        self.q.requires_grad_(False)
        pa, lp, _ = self.actor.draw(x, t, self.rng)
        vl = torch.minimum(*self.q(x, t, pa))
        aloss = (at * lp - vl).mean()
        self.opt_a.zero_grad(set_to_none=True)
        aloss.backward()
        agrad = torch.nn.utils.clip_grad_norm_(
            self.actor.parameters(), float("inf"), error_if_nonfinite=True
        )
        self.opt_a.step()
        self.q.requires_grad_(True)

        tloss = -(self.log_alpha * (lp.detach() + C["entropy_target"])).mean()
        self.opt_alpha.zero_grad(set_to_none=True)
        tloss.backward()
        tgrad = self.log_alpha.grad.abs().detach()
        if not torch.isfinite(tgrad):
            raise FloatingPointError("Nonfinite temperature gradient")
        self.opt_alpha.step()
        with torch.no_grad():
            for dst, src in zip(
                self.target.parameters(), self.q.parameters(), strict=True
            ):
                dst.lerp_(src, C["tau"])
        self.updates += 1
        return torch.stack(
            [qloss, aloss, at, ref.abs().max(), qgrad, agrad, tgrad]
        ).detach()
