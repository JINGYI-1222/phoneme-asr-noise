"""
Step 5: Compute Phoneme Error Rate (PER)
Input: data/predictions/{lang}/snr_x.jsonl
Output: data/metrics/{lang}/snr_x.json
"""

import argparse
import json
import os
import tempfile
from pathlib import Path


def edit_distance(ref: list, hyp: list) -> tuple:
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i-1] == hyp[j-1]:
                dp[i][j] = dp[i-1][j-1]
            else:
                dp[i][j] = 1 + min(
                    dp[i-1][j-1],
                    dp[i-1][j],
                    dp[i][j-1],
                )

    return dp[n][m], n


def evaluate_manifest(
    prediction_manifest: str,
    output_metrics: str,
) -> None:
    records = []
    with open(prediction_manifest, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not records:
        raise ValueError(f"Manifest is empty: {prediction_manifest}")

    lang = records[0].get("lang", "unknown")
    snr_db = records[0].get("snr_db", None)

    total_edits = 0
    total_ref_len = 0
    per_list = []

    for record in records:
        ref_phon = record.get("ref_phon", "")
        pred_phon = record.get("pred_phon", "")

        if not ref_phon:
            continue

        ref_tokens = list(ref_phon.strip().replace(" ", "").replace("ˈ", "").replace("ˌ", ""))
        hyp_tokens = list(pred_phon.strip().replace(" ", ""))


        edits, ref_len = edit_distance(ref_tokens, hyp_tokens)
        total_edits += edits
        total_ref_len += ref_len
        per_list.append(edits / ref_len if ref_len > 0 else 0)

    micro_per = total_edits / total_ref_len if total_ref_len > 0 else 0.0
    macro_per = sum(per_list) / len(per_list) if per_list else 0.0

    metrics = {
        "lang": lang,
        "snr_db": snr_db,
        "num_utterances": len(per_list),
        "total_phonemes": total_ref_len,
        "total_edits": total_edits,
        "per_micro": round(micro_per, 4),
        "per_macro": round(macro_per, 4),
        "per_percent": round(micro_per * 100, 2),
    }

    print(f"[{lang}] SNR={snr_db}dB  PER={micro_per*100:.2f}%  ({len(per_list)} utterances)")

    out_path = Path(output_metrics)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Atomic write
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=out_path.parent,
        suffix=".tmp",
        delete=False,
    ) as tmp_f:
        tmp_path = tmp_f.name
        json.dump(metrics, tmp_f, ensure_ascii=False, indent=2)

    os.replace(tmp_path, str(out_path))
    print(f"Evaluation results written to: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    evaluate_manifest(args.prediction, args.output)


if __name__ == "__main__":
    main()