"""Train CPA using archived episodes or a Python rollout callback."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .policy import save_actor
from .replay import build_replay
from .sac import SAC
from .settings import C, DECISIONS, EPISODES, LAST_ROUND, UPDATES

FIELDS = ("obs", "taken", "energy_kwh", "lwt_kwh", "family")


def episode_policy(actor, seed, round_number, scenario_seed):
    """Return a fresh stochastic policy for a single episode, with its own random stream."""
    if round_number == 0:
        rng = np.random.default_rng(992773 + scenario_seed)

        def uniform(obs, step):
            return rng.uniform(-1, 1, size=9).astype(np.float32)

        return uniform

    device = actor.node_order.device
    action_seed = 6600000 + seed * 100000 + round_number * 1009 + scenario_seed
    generator = torch.Generator(device=device).manual_seed(action_seed)

    @torch.inference_mode()
    def sample(obs, step):
        state = torch.as_tensor(obs, device=device, dtype=torch.float32).unsqueeze(0)
        clock = torch.tensor([step / DECISIONS], dtype=torch.float32, device=device)
        return actor.draw(state, clock, generator)[0][0].cpu().numpy()

    return sample


def fit(seed, collect_round, rounds=LAST_ROUND + 1, device="cpu"):
    """Collect twelve episodes before each block of updates. Keep all optimizer and RNG states."""
    if not 1 <= rounds <= LAST_ROUND + 1:
        raise ValueError("Expected between 1 and 51 complete rounds")
    learner = SAC(seed, device)
    replay = None
    capacity = (C["replay_limit"] // DECISIONS) * DECISIONS
    for r in range(rounds):
        # An external simulator may instead collect fresh data using one sampler per scene.
        def make_policy(scenario_seed, current_round=r):
            return episode_policy(learner.actor, seed, current_round, scenario_seed)

        episodes = collect_round(r, make_policy)
        if len(episodes["obs"]) != EPISODES:
            raise ValueError(f"Expected {EPISODES} episodes in round {r}")
        batch = build_replay(**{k: episodes[k] for k in FIELDS}, device=device)
        if replay is None:
            replay = batch
        else:
            replay = {
                k: torch.cat([v, batch[k]], 0)[-capacity:] for k, v in replay.items()
            }
        for _ in range(UPDATES):
            values = learner.update(replay).tolist()
            if (
                not np.isfinite(values).all()
                or not 0 < values[2] <= 10
                or values[3] > 1e5
            ):
                raise FloatingPointError(
                    f"Invalid learner output at update {learner.updates}"
                )
    return learner.actor


def unpack_observations(history, instant):
    """Expand the same released record at multiple lookback indices without interpolation."""
    if history.dtype != np.float32 or instant.dtype != np.float32:
        raise ValueError("Expected float32 history and instantaneous channels")
    n = len(history)
    lag_s = C["history_lookback_s"]
    oldest = max(lag_s) // C["hold_s"]
    if history.shape != (n, DECISIONS + 1 + oldest, 9, 6) or instant.shape != (
        n,
        DECISIONS + 1,
        9,
        8,
    ):
        raise ValueError("Unexpected history or instant dimensions")
    x = np.empty((n, DECISIONS + 1, 9, 64), dtype=np.float32)
    for j, lag in enumerate(lag_s):
        start = oldest - lag // C["hold_s"]
        x[..., 8 * j : 8 * j + 6] = history[:, start : start + DECISIONS + 1]
        x[..., 8 * j + 6] = (C["observation_lag_s"] + lag) / 615.0
        x[..., 8 * j + 7] = 1.0
    x[..., 56:] = instant
    return x


def read_episodes(path):
    """Read either one NPZ or all chronological parts of a bundled initialization."""
    path = Path(path)
    if path.is_dir():
        files = sorted(path.glob("*.npz"))
        if [p.name for p in files] != [f"{j:02d}.npz" for j in range(1, 18)]:
            raise ValueError("Supply the complete 17-part episode directory")
        parts = [read_episodes(p) for p in files]
        if any(len(part["obs"]) != 36 for part in parts):
            raise ValueError("Expected 36 episodes per part")
        return {k: np.concatenate([part[k] for part in parts]) for k in FIELDS}
    with np.load(path, allow_pickle=False) as a:
        episodes = {k: a[k] for k in FIELDS[1:]}
        if "obs" in a:
            episodes["obs"] = a["obs"]
        else:
            episodes["obs"] = unpack_observations(a["history"], a["instant"])
    n = len(episodes["obs"])
    if (
        not n
        or n % EPISODES
        or n > EPISODES * (LAST_ROUND + 1)
        or any(len(a) != n for a in episodes.values())
    ):
        raise ValueError("Supply 1 to 51 ordered rounds of 12 episodes each")
    return episodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--episodes", type=Path, required=True, help="Episode directory or array file in NPZ format"
    )
    parser.add_argument(
        "--seed",
        type=int,
        required=True,
        help="Actor, critic and replay initialization",
    )
    parser.add_argument("--device", default="cpu", help="PyTorch device (cpu or cuda)")
    parser.add_argument("--output", type=Path, required=True, help="New actor NPZ file")
    args = parser.parse_args()
    if args.output.suffix != ".npz" or args.output.exists():
        parser.error("Choose a new output filename ending in .npz")
    if not args.output.parent.is_dir():
        parser.error("The output directory must exist")
    torch.set_num_threads(1)
    data = read_episodes(args.episodes)

    def recorded(r, make_policy):
        return {k: v[r * EPISODES : (r + 1) * EPISODES] for k, v in data.items()}

    actor = fit(args.seed, recorded, len(data["obs"]) // EPISODES, args.device)
    save_actor(actor, args.output)


if __name__ == "__main__":
    main()
