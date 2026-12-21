# Predicted-gain activation

The included ridge model predicts the difference in 900 s farm energy between continuous policy activation (CPA) and local wind tracking (LWT). A positive prediction selects CPA. A zero or negative prediction selects LWT. The model runs once at the end of a 930 s warm-up.

This directory contains the fitted model and Python programs. The paired calibration table is in `../dataset/calibration.csv`. For new predictions, supply a file of observations. Run them inside this directory with Python 3.10+ and NumPy 1.22+ installed.

## Apply the fitted model

```sh
python3 -B selector.py --input histories.npy > choices.csv
```

The default model is `frozen_forecast.json`. To apply a different set of parameters, add `--model fitted_model.json`. Each output row contains the history identifier, predicted gain in kWh and binary PGA multiplier. A single history has shape `(120, 3, 2)`. A batch adds a leading history axis. A NumPy NPZ file may instead contain the array `released` and an optional vector `wid` of unique identifiers. Without identifiers, the program uses zero-based row indices.

* Each history spans −610 to −15 s in 5 s increments relative to the decision. Supply only observations already available after the 15 s measurement delay.
* The turbine axis lists turbines 1, 4 and 7 in one-based numbering. The last axis gives signed direction in degrees and wind speed in m/s. The original shape `(120, 9, 3)` is also accepted. In this case the code selects the same three turbines and ignores the third channel.
* Hold the chosen multiplier for 900 s. At every 30 s update, multiply the coordinated controller's current normalized offset request at each turbine by that multiplier. For LWT this yields zero offset. The local reference continues to update under both choices.

## Fit from a calibration table

```sh
python3 -B fit.py --table ../dataset/calibration.csv --output fitted_model.json
```

The study design has 96 unique histories with one row per combination of 16 cells and six ordinals. Row order is arbitrary. The CSV must have a header and the following columns.

| Columns | Meaning |
|---|---|
| `wid`, `cell`, `ordinal` | Unique history ID, cell 0–15, ordinal 0–5 |
| `x_1` | Mean speed over the 360 front-row samples, in m/s |
| `x_2` | Population standard deviation of the signed circular mean direction, in degrees |
| `x_3` through `x_7` | RMS direction differences at lags of 30, 60, 90, 120 and 150 s, in degrees |
| `x_8` through `x_12` | The five RMS differences divided by the larger of `x_2` and 1° |
| `E_G`, `E_83`, `E_109`, `E_137` | LWT energy followed by CPA energies for three policy instances, in kWh |

The response is the mean of the three CPA energies minus `E_G`. A single column `label` holding that response can replace the four energy columns. If both are present, the program checks agreement within 1e−8 kWh. For feature extraction, `selector.features` takes the circular mean across turbines at each sample, retains signed angles without unwrapping, and uses all valid pairs at each lag.

## Fit from observations and power

```sh
python3 -B fit.py --samples calibration.npz --output fitted_model.json
```

Provide an NPZ file with these arrays. Use numeric or fixed-width string arrays that can be loaded without pickle.

| Key | Shape | Contents |
|---|---|---|
| `wid`, `cell`, `ordinal` | each `(96,)` | Same design as the CSV |
| `released` | `(96, 120, 3, 2)` | Front-row observations in the order above |
| `power_W` | `(96, 4, 180, 9)` | Electrical power in watts by history, controller, sample and turbine |
| `source` | `(4,)` | Controller codes `[0, 83, 109, 137]` with 0 for LWT |
| `elapsed_s` | `(180,)` | Right endpoints from 5 to 900 s in 5 s increments |

The code sums power over time for each turbine, multiplies by 5/3,600,000 to convert to kWh, then sums over turbines. Both fit commands create a new output file. Omit `--output` to print JSON to standard output.

## Model and training procedure

The programs adapt ridge regression and predicted-gain activation. `config.json` records the study parameters. Each training fold standardizes the features using its own means and population standard deviations. A standard deviation at or below 1e−9 is replaced by 1. The unpenalized intercept equals the mean training gain. The 12 slopes minimize the sum of squared residuals plus twice the squared Euclidean norm of the slopes.

The six-fold procedure holds out one ordinal at a time. A separate fit uses all 96 rows for deployment. The model file contains the feature means `mu`, standard deviations `sd`, intercept `b` and slopes `beta`. Its additional `scale` field is 1.4826 times the median absolute held-out error, clipped to [60, 180] kWh. The binary decision uses only the predicted gain.

```python
gain_kWh = b + ((x - mu) / sd) @ beta
activate = int(gain_kWh > 0)
```

The frozen parameters were calibrated on simulated histories for a nine-turbine array. Transfer to other sites or inflow conditions has not been established.
