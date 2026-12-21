"""Fit the study's ridge model to a supplied calibration table or raw arrays."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

if __package__:
    from .selector import CONFIG, PGA, features, predict
else:
    from selector import CONFIG, PGA, features, predict

SOURCES = [0, *CONFIG["policy_sources"]]
N_CELLS = CONFIG["fit_cells"]
N_FOLDS = CONFIG["fit_ordinals"]
N_FIT = N_CELLS * N_FOLDS


def fit_order(wid, ordinal, cell):
    """Sort by held-out ordinal, then cell. Each pair must occur exactly once."""
    if any(np.shape(v) != (N_FIT,) for v in (wid, ordinal, cell)):
        raise ValueError(f"Expected {N_FIT} IDs, ordinals and cells")
    if len(set(wid)) != N_FIT or any(not str(w).strip() for w in wid):
        raise ValueError("Expected unique, nonempty history IDs")
    order = np.lexsort((cell, ordinal))
    if not (np.array_equal(np.asarray(ordinal)[order], np.arange(N_FIT) // N_CELLS)
            and np.array_equal(np.asarray(cell)[order], np.arange(N_FIT) % N_CELLS)):
        raise ValueError("Supply one row per ordinal and cell")
    return order


def gains(energies):
    """Mean coordinated energy less the shared local-tracking energy, in kWh."""
    return energies[:, 1:].mean(axis=1) - energies[:, 0]


def table_inputs(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        table = csv.DictReader(stream)
        rows = list(table)
        fields = set(table.fieldnames or [])
    required = {"wid", "ordinal", "cell", *[f"x_{j}" for j in range(1, 13)]}
    if not required <= fields:
        raise ValueError(f"Missing columns {sorted(required - fields)}")
    order = fit_order([r["wid"] for r in rows], [int(r["ordinal"]) for r in rows],
                      [int(r["cell"]) for r in rows])
    x = np.array([[float(r[f"x_{j}"]) for j in range(1, 13)] for r in rows])
    keys = ["E_G", *[f"E_{s}" for s in SOURCES[1:]]]
    if set(keys) <= fields:
        y = gains(np.array([[float(row[k]) for k in keys] for row in rows]))
        if "label" in fields:
            np.testing.assert_allclose(y, [float(r["label"]) for r in rows],
                                       rtol=0, atol=1e-8, equal_nan=False)
    elif "label" in fields and fields.isdisjoint(keys):
        y = np.array([float(row["label"]) for row in rows])
    else:
        raise ValueError(f"Supply all energy columns {keys} or only the gain column label")
    return x[order], y[order]


def raw_inputs(path):
    """Integrate 5 s right-endpoint powers per turbine, then sum over turbines."""
    with np.load(path, allow_pickle=False) as data:
        order = fit_order(data["wid"], data["ordinal"], data["cell"])
        released = data["released"]
        power = data["power_W"]
        np.testing.assert_array_equal(data["source"], SOURCES)
        dt = CONFIG["sample_interval_s"]
        times = np.arange(dt, CONFIG["evaluation_s"] + 1, dt)
        np.testing.assert_array_equal(data["elapsed_s"], times)
    if len(released) != N_FIT:
        raise ValueError("Expected one history per calibration row")
    if power.shape != (N_FIT, len(SOURCES), len(times), 9) or not np.isfinite(power).all():
        raise ValueError("Invalid turbine powers")
    x = np.array([features(obs) for obs in released])
    energies = (power.sum(axis=2, dtype=np.float64) * dt / 3_600_000).sum(axis=2)
    return x[order], gains(energies)[order]


def ridge(x, y):
    """Unpenalized intercept, slopes penalized against the sum of squares."""
    mu = x.mean(axis=0)
    sd = x.std(axis=0, ddof=0)
    sd = np.where(sd > PGA["standardization_floor"], sd, 1.0)
    z = (x - mu) / sd
    b = float(y.mean())
    beta = np.linalg.solve(z.T @ z + PGA["ridge_penalty"] * np.eye(12), z.T @ (y - b))
    return dict(mu=mu, sd=sd, b=b, beta=beta)


def opening_fit(x, y):
    """Compute ordinal-held-out predictions, then fit all 96 calibration rows."""
    if x.shape != (N_FIT, 12) or y.shape != (N_FIT,):
        raise ValueError("Expected 96 x 12 predictors and 96 gains")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite FIT inputs")
    held_out = np.empty(N_FIT)
    folds = []
    for ordinal in range(N_FOLDS):
        mask = np.arange(N_FIT) // N_CELLS == ordinal
        fold = ridge(x[~mask], y[~mask])
        held_out[mask] = predict(fold, x[mask])
        folds.append(fold)
    model = ridge(x, y)
    # The dispersion estimate is auxiliary. Activation uses the sign of the gain.
    scale = float(PGA["scale_multiplier"] * np.median(abs(y - held_out)))
    model["scale"] = float(np.clip(scale, *PGA["scale_clip_kWh"]))
    return model, held_out, folds, scale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--table", type=Path, help="CSV of calibration features and energy labels")
    source.add_argument("--samples", type=Path, help="NPZ of released observations and turbine powers")
    parser.add_argument("--output", type=Path, help="New model JSON file. Defaults to stdout.")
    args = parser.parse_args()
    x, y = table_inputs(args.table) if args.table else raw_inputs(args.samples)
    model, _, _, _ = opening_fit(x, y)
    text = json.dumps({k: np.asarray(v).tolist() for k, v in model.items()}, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
