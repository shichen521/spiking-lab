"""Run the associative cue-learning toy task and save its result."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spiking_lab.tasks import run_associative_task  # noqa: E402


def main():
    res = run_associative_task(trials=60)
    out_dir = ROOT / "benchmarks" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "toy_task.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"final_w={res['final_w']} cue_a_spikes={res['cue_a_spikes']} "
          f"cue_b_spikes={res['cue_b_spikes']}")


if __name__ == "__main__":
    main()
