"""
Step 1: Build a clean manifest file
Input: data/raw/{lang}/wav/*.wav + data/raw/{lang}/transcripts.tsv
Output: data/manifests/{lang}/clean.jsonl
"""

import argparse
import hashlib
import json
import os
import tempfile
import soundfile as sf
from pathlib import Path


def compute_md5(filepath: str) -> str:
    h = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def load_transcripts(tsv_path: str) -> dict:
    transcripts = {}
    with open(tsv_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t", 1)
            if len(parts) == 2:
                stem, text = parts
                transcripts[stem.strip()] = text.strip()
    return transcripts


def build_manifest(lang: str, raw_dir: str, manifest_dir: str) -> None:
    wav_dir = Path(raw_dir) / lang / "wav"
    tsv_path = Path(raw_dir) / lang / "transcripts.tsv"
    out_dir = Path(manifest_dir) / lang
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "clean.jsonl"

    if not tsv_path.exists():
        raise FileNotFoundError(f"Transcript file not found: {tsv_path}")
    transcripts = load_transcripts(str(tsv_path))

    wav_files = sorted(wav_dir.glob("*.wav"))
    if not wav_files:
        raise ValueError(f"No wav files found in {wav_dir}")

    records = []
    for wav_path in wav_files:
        stem = wav_path.stem
        utt_id = f"{lang}_{stem}"

        info = sf.info(str(wav_path))
        sr = info.samplerate
        duration_s = info.duration

        ref_text = transcripts.get(stem, "")
        if not ref_text:
            print(f"  [Warning] Transcript not found for {stem}, skipping")
            continue

        record = {
            "utt_id": utt_id,
            "lang": lang,
            "wav_path": str(wav_path).replace("\\", "/"),
            "ref_text": ref_text,
            "ref_phon": None,
            "sr": sr,
            "duration_s": round(duration_s, 4),
            "snr_db": None,
            "audio_md5": compute_md5(str(wav_path)),
        }
        records.append(record)

    print(f"[{lang}] Found {len(records)} valid records")

    # Atomic write
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=out_dir,
        suffix=".tmp",
        delete=False,
    ) as tmp_f:
        tmp_path = tmp_f.name
        for record in records:
            tmp_f.write(json.dumps(record, ensure_ascii=False) + "\n")

    os.replace(tmp_path, str(out_path))
    print(f"[{lang}] Manifest written to: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", required=True)
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--manifest-dir", default="data/manifests")
    args = parser.parse_args()
    build_manifest(args.lang, args.raw_dir, args.manifest_dir)


if __name__ == "__main__":
    main()