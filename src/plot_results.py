"""
Step 6: Plot PER vs SNR performance curve
Input: data/metrics/{lang}/*.json
Output: data/figures/per_vs_snr.png
"""

import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")


def load_metrics(metrics_dir: str, languages: list) -> dict:
    results = {}
    for lang in languages:
        lang_dir = Path(metrics_dir) / lang
        if not lang_dir.exists():
            print(f"  [Warning] Metrics directory not found for {lang}")
            continue

        lang_results = []
        for json_file in sorted(lang_dir.glob("*.json")):
            with open(json_file, "r", encoding="utf-8") as f:
                metrics = json.load(f)
            snr_db = metrics.get("snr_db")
            per = metrics.get("per_micro", 0)
            if snr_db is not None:
                lang_results.append((snr_db, per * 100))

        lang_results.sort(key=lambda x: x[0], reverse=True)
        results[lang] = lang_results
        print(f"  [{lang}] Loaded {len(lang_results)} SNR levels")

    return results


def plot_per_vs_snr(results: dict, output_path: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.tab10.colors

    all_snrs = set()

    for i, (lang, lang_results) in enumerate(results.items()):
        if not lang_results:
            continue
        snrs = [x[0] for x in lang_results]
        pers = [x[1] for x in lang_results]
        all_snrs.update(snrs)

        ax.plot(
            snrs, pers,
            marker="o",
            color=colors[i % len(colors)],
            label=f"{lang.upper()}",
            linewidth=2,
            markersize=6,
        )

    # Cross-lingual average curve
    if len(results) > 1:
        all_snrs_sorted = sorted(all_snrs, reverse=True)
        mean_pers = []
        for snr in all_snrs_sorted:
            pers_at_snr = []
            for lang_results in results.values():
                for s, p in lang_results:
                    if s == snr:
                        pers_at_snr.append(p)
                        break
            if pers_at_snr:
                mean_pers.append((snr, np.mean(pers_at_snr)))

        if mean_pers:
            ax.plot(
                [x[0] for x in mean_pers],
                [x[1] for x in mean_pers],
                marker="s",
                color="black",
                label="Cross-lingual Mean",
                linewidth=3,
                markersize=8,
                linestyle="--",
            )

    ax.set_xlabel("SNR (dB)", fontsize=13)
    ax.set_ylabel("PER (%)", fontsize=13)
    ax.set_title("Phoneme Error Rate vs Signal-to-Noise Ratio", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.invert_xaxis()

    plt.tight_layout()

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Figure saved to: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics-dir", default="data/metrics")
    parser.add_argument("--languages", nargs="+", required=True)
    parser.add_argument("--output", default="data/figures/per_vs_snr.png")
    args = parser.parse_args()

    results = load_metrics(args.metrics_dir, args.languages)
    plot_per_vs_snr(results, args.output)


if __name__ == "__main__":
    main()