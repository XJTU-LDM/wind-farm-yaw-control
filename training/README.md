# Nine-turbine coordinated yaw policy

The three graph policy actors implement continuous policy activation (CPA) for the nine-turbine study. Each file in `weights/` contains the frozen actor tensors for one initialization (83, 109 or 137), stored in NumPy format. Inference requires Python 3.10+, NumPy and PyTorch. The same dependencies support training on the supplied episodes.

## Use a frozen actor

Run Python from the repository root. The example expects a batch of farm observations in `observations.npy` and the corresponding elapsed control times, in seconds, in `elapsed_s.npy`.

```python
import numpy as np
from training.policy import frozen_actor, predict

actor = frozen_actor(83)
states = np.load("observations.npy", allow_pickle=False)  # (B, 9, 64)
seconds = np.load("elapsed_s.npy", allow_pickle=False)   # (B,)
offsets = predict(actor, states, seconds)                # (B, 9)
```

The deterministic output is the hyperbolic tangent of the policy mean. At a decision, use `observation.target(ports, tick, alpha * offsets[i])` for the nine requested headings in degrees. The activation multiplier is 1 for CPA and 0 for local wind tracking (LWT). The target adds up to ±20° to each local reference and is clipped at ±40°. Hold it for six 5 s steps. The external actuator limits travel to 1.5° per step.

To build an observation, initialize `training.observation.Telemetry(xy)` with the nine turbine positions in metres. The turbine order is x = (0, 6, 12) rotor diameters repeated for each y = −4, 0, 4. The diameter is 178.3 m. Populate its arrays at 5 s intervals.

| Field | Shape at tick k | Contents |
|---|---|---|
| `obs` | (k + 1, 9, 3) | Signed local direction in farm coordinates (°), speed (m/s), measured power (W) |
| `head` | (k + 1, 9) | Actual headings in farm coordinates (°) |
| `commands` | (k, 9) | Heading targets applied over preceding steps (°) |

Use `training.observation.state(ports, k, previous_action)` at k = 186 + 6j. The 930 s warm-up uses LWT. Initialize the previous action with nine zeros, then pass the preceding applied normalized offsets. The state builder enforces the 15 s measurement delay. Use elapsed time 30j seconds for both training and the shorter 900 s study evaluation. The actor always divides time by 1800 s.

## Train with paired episodes

Use the directory for the matching initialization in `dataset/`. Each row represents a complete episode. Keep rows in collection order and match the controlled and LWT runs on inflow, warm state and measurement errors. The learner reads each block of 12 episodes in order. Fresh simulations require an external wind farm model.

The following arrays define the input after loading. The bundled files store observations as two arrays to avoid duplicating the same measurements across lagged features. The loader also accepts an expanded array named `obs`.

| Key | Shape | Values |
|---|---|---|
| `obs` | (N, 61, 9, 64) | Float32 states at 0, 30, …, 1800 s |
| `taken` | (N, 60, 9) | Float32 normalized actions in [−1, 1] |
| `energy_kwh` | (N, 90) | Float64 farm energy in each consecutive 30 s interval, including 900 s of return to LWT |
| `lwt_kwh` | (N, 90) | Float64 energy of matched LWT throughout |
| `family` | (N,) | Integers 0 for gradual, 1 for rapid and 2 for Mann inflows |

`training.replay.interval_energy` converts a (540, 9) array of simulated electrical power in watts at successive 5 s right endpoints into one row of interval energies. For each 30 s interval the reward is the paired energy difference divided by 136.0278235728419 kWh. The final controlled reward includes the tail differences with discounts 0.99 through 0.99³⁰. The final transition is terminal.

```bash
python -m training.train --episodes dataset/episodes_83 --seed 83 --output trained_83.npz
```

The command starts a new fit on CPU. Pass `--device cuda` for a CUDA-enabled PyTorch installation. Supply a new output filename. Load the fitted actor with `training.policy.read_actor("trained_83.npz")`. The saved actors contain inference parameters only.

The original schedule uses N = 612 episodes per initialization. Round 0 contains 12 shared gradual-inflow episodes with uniform random actions. Each of the next 50 rounds adds four episodes per inflow class, collected with the preceding policy. Each round runs 720 updates on the growing replay pool, with 256 joint transitions sampled uniformly with replacement per update. Each complete training sequence contains 36,720 updates. Shorter inputs in complete groups of 12 train for the corresponding number of rounds. See `config.json` for optimizer and control settings.

For fresh closed-loop collection, call `training.train.fit(seed, collect_round)` from Python. Implement `collect_round(round_number, make_policy)` to return the five arrays above for 12 new episodes. For each episode, call `sample = make_policy(scenario_seed)` once, then `sample(state, j)` for j = 0, …, 59. The sampler uses uniform exploration in round 0 and the current stochastic actor thereafter. The caller supplies the plant dynamics, observations and matched energy measurements. The function returns the fitted actor.

The command-line mode uses the supplied trajectories throughout. Exact regeneration of a historical policy depends on the original trajectories, random streams and numerical environment. Use the packaged actors for inference with the published parameters.
