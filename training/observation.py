"""Construct CPA observations and targets from farm-coordinate telemetry."""

import numpy as np
from .settings import C, DT, HOLD

LAG = C["observation_lag_s"] // DT
LOOKBACK = np.array(C["history_lookback_s"]) // DT


class Telemetry:
    def __init__(self, xy):
        self.xy = np.asarray(xy, dtype=float)
        if self.xy.shape != (9, 2):
            raise ValueError("Expected nine turbine positions in metres")
        self.obs, self.head, self.commands = [], [], []

    def release(self, tick):
        if not 0 <= tick < len(self.obs):
            raise IndexError(tick)
        return max(0, tick - LAG)

    def references(self, tick):
        r = self.release(tick)
        a = np.asarray(self.obs[max(r - 5, 0) : r + 1])[:, :, 0]
        radians = np.deg2rad(a)
        direction = np.rad2deg(
            np.arctan2(np.sin(radians).mean(0), np.cos(radians).mean(0))
        )
        return np.clip(direction, -C["reference_limit_deg"], C["reference_limit_deg"])


def state(ports, tick, previous_action):
    release = ports.release(tick)
    rows = []
    for lag in LOOKBACK:
        at = release - lag
        if at < 0:
            rows.append(np.zeros((9, 8)))
            continue
        angle, speed, power = np.asarray(ports.obs[at]).T
        angle = np.deg2rad(angle)
        command = np.asarray(ports.commands[at - 1]) if at else np.zeros(9)
        rows.append(
            np.column_stack(
                (
                    np.sin(angle),
                    np.cos(angle),
                    speed / 10,
                    power / 1e7,
                    np.asarray(ports.head[at]) / 40,
                    command / 40,
                    np.full(9, (tick - at) * DT / 615),
                    np.ones(9),
                )
            )
        )
    head = np.asarray(ports.head[tick])
    past = np.asarray(ports.commands[tick - 1]) if tick else np.zeros(9)
    xy = (ports.xy - ports.xy.mean(0)) / (C["diameter_m"] * 16.0)
    references = ports.references(tick)
    prior_tick = max(0, tick - HOLD)
    motion = np.abs(np.diff(np.asarray(ports.head[prior_tick : tick + 1]), axis=0)).sum(
        0
    )
    instant = np.column_stack(
        (
            head / 40,
            past / 40,
            previous_action,
            references / 25,
            (references - head) / 65,
            motion / 9,
            xy,
        )
    )
    return np.hstack([*rows, instant]).astype(np.float32)


def normalize_bias(bias):
    a = np.asarray(bias)
    if a.shape != (C["turbines"],) or a.dtype not in (
        np.dtype("float32"),
        np.dtype("float64"),
    ):
        raise TypeError("Expected one normalized float32/float64 per turbine")
    if not np.isfinite(a).all() or np.any(np.abs(a) > 1.0):
        raise ValueError("Normalized continuous bias must be finite and in [-1,1]")
    return a


def target(ports, tick, action):
    a = normalize_bias(action)
    return np.clip(
        ports.references(tick) + C["bias_limit_deg"] * a,
        -C["target_limit_deg"],
        C["target_limit_deg"],
    )
