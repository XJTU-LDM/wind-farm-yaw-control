"""Convert paired episodes into the growing CPA replay buffer."""

import numpy as np
import torch

from .settings import C, DECISIONS, DT, HOLD, TAIL


def interval_energy(power_w):
    """Integrate one episode of 540 right endpoints, in W, to 90 farm totals in kWh."""
    p = np.asarray(power_w, dtype=np.float64)
    if (
        p.shape != ((DECISIONS + TAIL) * HOLD, C["turbines"])
        or not np.isfinite(p).all()
    ):
        raise ValueError("Expected 540 by 9 finite power measurements")
    # Preserve the original accumulation order (ticks, conversion, then turbines).
    per_turbine = (
        p.reshape(DECISIONS + TAIL, HOLD, C["turbines"]).sum(1) * DT / 3_600_000.0
    )
    return per_turbine.sum(-1)


def rewards(energy_kwh, lwt_kwh):
    """Paired rewards under the frozen zero travel coefficient, one episode per row."""
    e, baseline = (np.asarray(a, dtype=np.float64) for a in (energy_kwh, lwt_kwh))
    if e.ndim != 2 or e.shape[1] != DECISIONS + TAIL or baseline.shape != e.shape:
        raise ValueError("Expected paired energy matrices with 90 columns")
    if C["lambda_training"] != 0:
        raise ValueError("This replay stores energy for the zero-penalty setting")
    r = C["reward_multiplier"] * (e - baseline) / C["E_ref_kWh"]
    folded = r[:, :DECISIONS].copy()
    weights = C["gamma"] ** np.arange(1, TAIL + 1)
    for result, row in zip(folded, r, strict=True):
        result[-1] += np.dot(weights, row[DECISIONS:])
    np.testing.assert_allclose(
        folded @ (C["gamma"] ** np.arange(DECISIONS)),
        r @ (C["gamma"] ** np.arange(DECISIONS + TAIL)),
        rtol=5e-13,
        atol=1e-10,
    )
    return folded.astype(np.float32)


def build_replay(obs, taken, energy_kwh, lwt_kwh, family, device="cpu"):
    """Convert ordered complete episodes to the original learner's joint-transition fields."""
    obs = np.asarray(obs, dtype=np.float32)
    act = np.asarray(taken, dtype=np.float32)
    family = np.asarray(family, dtype=np.int64)
    n = len(obs)
    if obs.shape != (n, DECISIONS + 1, 9, 64) or act.shape != (n, DECISIONS, 9):
        raise ValueError("Expected complete joint observations and actions")
    if family.shape != (n,) or not np.isin(family, [0, 1, 2]).all():
        raise ValueError("Expected one family index 0, 1 or 2 per episode")
    if n == 0 or len(energy_kwh) != n or np.abs(act).max() > 1:
        raise ValueError("Invalid episode count or normalized action")
    row = np.arange(DECISIONS)
    fields = dict(
        x=obs[:, :-1].reshape(-1, 9, 64),
        next_x=obs[:, 1:].reshape(-1, 9, 64),
        act=act.reshape(-1, 9),
        reward=rewards(energy_kwh, lwt_kwh).reshape(-1),
        terminal=np.tile(row == DECISIONS - 1, n),
        t=np.tile(row / DECISIONS, n),
        next_t=np.tile((row + 1) / DECISIONS, n),
        family=np.repeat(family, DECISIONS),
    )
    if not all(np.isfinite(v).all() for v in fields.values()):
        raise ValueError("Non-finite replay data")
    return {
        k: torch.as_tensor(
            v, device=device, dtype=torch.int64 if k == "family" else torch.float32
        )
        for k, v in fields.items()
    }
