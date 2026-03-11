"""
Step 3: Add Gaussian white noise to audio with specified SNR
Input: data/manifests/{lang}/clean.jsonl
Output: data/noisy/{lang}/snr_{x}/*.wav
        data/manifests/{lang}/noisy/snr_{x}.jsonl
"""

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf


def add_noise(
    signal: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
) -> np.ndarray:
    signal_power = np.mean(signal ** 2)
    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear
    noise = rng.normal(
        loc=0.0,
        scale=np.sqrt(noise_power),
        size=signal.shape,
    )
    return signal + noise


def add_noise_to_file(
    input_wav: str,
    output_wav: str,
    snr_db: float,
    seed: int | None = None,
) -> None:
    signal, sr = sf.read(input_wav)
    if signal.ndim != 1:
        raise ValueError("Only mono audio is supported")
    rng = np.random.default_rng(seed)
    noisy_signal = add_noise(signal, snr_db, rng)
    noisy_signal = np.clip(noisy_signal, -1.0, 1.0)
    sf.write(output_wav, noisy_signal, sr)


def snr_to_tag(snr_db: float) -> str:
    if snr_db >= 0:
        return f"snr_{int(snr_db)}"
    else:
        return f"snr_neg{int(abs(snr_db))}"


def process_manifest(
    clean_manifest: str,
    lang: str,
    snr_db: float,
    noisy_dir: str,
    manifest_dir: str,
    seed: int = 42,
) -> None:
    snr_tag = snr_to_tag(snr_db)

    noisy_wav_dir = Path(noisy_dir) / lang / snr_tag
    noisy_wav_dir.mkdir(parents=True, exist_ok=True)

    noisy_manifest_dir = Path(manifest_dir) / lang / "noisy"
    noisy_manifest_dir.mkdir(parents=True, exist_ok=True)
    noisy_manifest_path = noisy_manifest_dir / f"{snr_tag}.jsonl"

    clean_records = []
    with open(clean_manifest, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                clean_records.append(json.loads(line))

    print(f"[{lang}] SNR={snr_db}dB: Processing {len(clean_records)} records...")

    noisy_records = []
    for record in clean_records:
        utt_id = record["utt_id"]
        clean_wav = record["wav_path"]

        wav_name = Path(clean_wav).name
        noisy_wav = str(noisy_wav_dir / wav_name)

        utt_seed = (seed + abs(hash(utt_id))) % (2**32)

        add_noise_to_file(clean_wav, noisy_wav, snr_db, seed=utt_seed)

        noisy_record = dict(record)
        noisy_record["wav_path"] = noisy_wav.replace("\\", "/")
        noisy_record["snr_db"] = snr_db
        noisy_records.append(noisy_record)

    # Atomic write
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=noisy_manifest_dir,
        suffix=".tmp",
        delete=False,
    ) as tmp_f:
        tmp_path = tmp_f.name
        for record in noisy_records:
            tmp_f.write(json.dumps(record, ensure_ascii=False) + "\n")

    os.replace(tmp_path, str(noisy_manifest_path))
    print(f"[{lang}] SNR={snr_db}dB manifest written to: {noisy_manifest_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--lang", required=True)
    parser.add_argument("--snr-db", type=float, required=True)
    parser.add_argument("--noisy-dir", default="data/noisy")
    parser.add_argument("--manifest-dir", default="data/manifests")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    process_manifest(
        clean_manifest=args.manifest,
        lang=args.lang,
        snr_db=args.snr_db,
        noisy_dir=args.noisy_dir,
        manifest_dir=args.manifest_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()