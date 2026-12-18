"""Recompute the cell accuracies of Figure 2a from the per-item scores.

Reads data/scored/results_main.csv (one row per base model, configuration and item) and prints
the mean score of each cell in percent, the mean over base models, and the A3 - A0 and A4 - A3
differences in percentage points. Uses the Python standard library only.

    python3 summarize_results.py
"""
import csv
import pathlib
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parent
MODELS = [("gpt-5.4", "GPT-5.4"), ("gpt-5.4-mini", "GPT-5.4-mini"),
          ("gpt-5.4-nano", "GPT-5.4-nano"), ("deepseek-v4", "DeepSeek-V4")]
CONFIGS = ["A0", "A1", "A2", "A3", "A4"]


def main():
    total, count = defaultdict(float), defaultdict(int)
    with open(ROOT / "data" / "scored" / "results_main.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["model"], row["configuration"])
            total[key] += float(row["score"])
            count[key] += 1
    acc = {k: 100 * total[k] / count[k] for k in total}

    print("Cell accuracy (%), " + f"{count[('gpt-5.4', 'A0')]:,} items per cell\n")
    print("| Base model | " + " | ".join(CONFIGS) + " | A3 - A0 (pp) | A4 - A3 (pp) |")
    print("|---" * (len(CONFIGS) + 3) + "|")
    for key, name in MODELS:
        cells = [f"{acc[(key, c)]:.1f}" for c in CONFIGS]
        d30 = acc[(key, "A3")] - acc[(key, "A0")]
        d43 = acc[(key, "A4")] - acc[(key, "A3")]
        print(f"| {name} | " + " | ".join(cells) + f" | {d30:+.1f} | {d43:+.1f} |")
    means = [sum(acc[(k, c)] for k, _ in MODELS) / len(MODELS) for c in CONFIGS]
    print("| Mean | " + " | ".join(f"{m:.1f}" for m in means) + " | | |")


if __name__ == "__main__":
    main()
