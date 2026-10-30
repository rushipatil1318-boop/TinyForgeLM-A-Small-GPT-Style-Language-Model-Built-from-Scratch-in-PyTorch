"""One command: data preparation, half-run, fresh-process resume, final validation."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train_debug.json")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    output = Path(config["output_dir"])
    total_updates = config["training_target_tokens"] // (
        config["batch_size"] * config["context_length"]
    )
    command = [sys.executable, "-m", "scripts.train_debug", "--config", args.config]
    start = time.perf_counter()
    if not (output / "checkpoint.pt").exists():
        subprocess.run(command + ["--stop-after", str(max(1, total_updates // 2))], check=True)
    subprocess.run(command + ["--resume"], check=True)
    print(f"Baseline command wall time: {time.perf_counter() - start:.2f} seconds.")
    print(f"Inspect checkpoint.pt, training_log.jsonl and summary_{total_updates}.json in {output}.")


if __name__ == "__main__":
    main()
