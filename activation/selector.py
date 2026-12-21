"""Predict the energy gain and choose whether to activate the coordinated controller."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = HERE / "frozen_forecast.json"
CONFIG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
PGA = CONFIG["pga"]
N = CONFIG["samples"]
FRONT = np.array(CONFIG["front_turbines_1_based"]) - 1


def load_model(path=DEFAULT_MODEL):
    model = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("mu", "sd", "beta"):
        values = np.asarray(model[key], dtype=np.float64)
        if values.shape != (12,) or not np.isfinite(values).all():
            raise ValueError(f"Invalid {key} in model")
        model[key] = values
    model["b"] = float(model["b"])
    if (model["sd"] <= 0).any() or not np.isfinite(model["b"]):
        raise ValueError("Invalid standard deviations or intercept")
    return model


def observations(released):
    """Return front-row directions in radians and speeds in m/s."""
    obs = np.asarray(released, dtype=np.float64)
    # Advanced indexing preserves the turbine-first reduction order.
    if obs.shape == (N, 3, 2):
        indices = np.arange(3)
    elif obs.shape == (N, 9, 3):
        indices = FRONT
    else:
        raise ValueError(f"Expected ({N}, 3, 2) or ({N}, 9, 3), got {obs.shape}")
    direction = obs[:, indices, 0]
    speed = obs[:, indices, 1]
    if not np.isfinite(direction).all() or not np.isfinite(speed).all():
        raise ValueError("Nonfinite front-row observations")
    radians = np.angle(np.exp(1j * np.deg2rad(direction)).mean(axis=1))
    return radians, speed


def features(released):
    """The PGA predictors use signed angles before unwrapping."""
    radians, speed = observations(released)
    d = np.rad2deg(radians)
    sd = d.std(ddof=0)
    rms = np.array([np.sqrt(np.mean(np.square(d[k:] - d[:-k])))
                    for k in PGA["lags_samples"]])
    return np.r_[speed.mean(), sd, rms, rms / max(sd, PGA["direction_sd_floor_deg"])]


def predict(model, x):
    return model["b"] + ((np.asarray(x) - model["mu"]) / model["sd"]) @ model["beta"]


def decide(released, model):
    """Return predicted gain in kWh and the multiplier for the 900 s interval."""
    gain = float(predict(model, features(released)))
    if not np.isfinite(gain):
        raise ValueError("Nonfinite predicted gain")
    return gain, int(gain > PGA["activate_above_kWh"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Ridge parameters in JSON")
    parser.add_argument("--input", type=Path, required=True,
                        help="NPY observations or NPZ with released and optional wid arrays")
    args = parser.parse_args()
    model = load_model(args.model)
    values = np.load(args.input, allow_pickle=False)
    ids = None
    if isinstance(values, np.ndarray):
        released = values
    else:
        with values as archive:
            released = archive["released"]
            if "wid" in archive.files:
                ids = archive["wid"]
    if released.ndim == 3:
        released = released[None, ...]
    if released.ndim != 4 or not len(released):
        raise ValueError("Expected one history or a nonempty batch of histories")
    if ids is None:
        ids = np.arange(len(released))
    if ids.ndim != 1 or len(ids) != len(released) or len(set(ids)) != len(ids):
        raise ValueError("Supply one unique ID per history")
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["wid", "predicted_gain_kWh", "PGA"])
    for wid, obs in zip(ids, released):
        out.writerow([wid, *decide(obs, model)])


if __name__ == "__main__":
    main()
