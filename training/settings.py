"""Frozen inputs for the CPA replay and inference modules."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEEDS = (83, 109, 137)
C = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
DT = C["dt_s"]
HOLD = C["hold_s"] // DT
DECISIONS = C["main_s"] // C["hold_s"]
TAIL = C["tail_s"] // C["hold_s"]
EPISODES = C["episodes_per_round"]
UPDATES = int(EPISODES * DECISIONS * C["update_ratio"])
LAST_ROUND = C["last_round"]
