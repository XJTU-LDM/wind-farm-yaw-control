# Training data for the nine-turbine controller

## Policy learning

Each initialization directory contains 612 complete training episodes in collection order, with 60 joint decisions per episode. The three actor initializations share their first 12 exploration episodes. Across the three initialization directories this yields 110,160 learner transitions and 108,720 transitions after counting the common exploration block once. The directories retain that block for each learner. The sample counts describe training exposure.

Each directory holds 17 ordered NPZ parts. Each part contains 36 complete episodes from three consecutive rounds, with no overlap between parts. Keep all 17 parts together. The training program accepts the directory as a single input.

Load the paired trajectories with `training.train.read_episodes`. The NPZ arrays have no object or pickle dependencies.

| Array | Shape | Meaning |
|---|---|---|
| history | 612 × 81 × 9 × 6 | Shared sequence of observed channels, from 600 s before the first action to the last decision boundary in 30 s increments |
| instant | 612 × 61 × 9 × 8 | Instantaneous policy features at each decision boundary |
| taken | 612 × 60 × 9 | Policy requests in normalized units |
| energy_kwh | 612 × 90 | Farm energy per 30 s in the control arm, including 30 intervals of local tracking after control |
| lwt_kwh | 612 × 90 | Paired local tracking energy in kWh on the same time grid |
| family | 612 | Inflow class for each episode |

The loader gathers the 0, 30, 60, 120, 240, 420 and 600 s lags, adds the normalized measurement age and validity fields and combines these with the instantaneous features. The resulting array has shape (612, 61, 9, 64). Energy pairs are retained in double precision. See the [training guide](../training/README.md) for units, action scaling and reward construction.

## Energy gain prediction

The CSV contains all 96 simulated calibration histories, one per row. The columns identify the history, sampling cell and fold, followed by 12 front-row features and the signed energy difference in kWh. The target is the mean 900 s energy from the three policy instances minus the matched tracking energy. The [predictor guide](../activation/README.md) defines feature order and model fitting.
