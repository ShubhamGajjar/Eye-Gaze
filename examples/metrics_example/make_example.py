"""Regenerate examples/metrics_example/SYN01_example (deterministic; see README.md)."""

from pathlib import Path

from pogbench.worked_example import build_example

if __name__ == "__main__":
    print(build_example(Path(__file__).resolve().parent))
