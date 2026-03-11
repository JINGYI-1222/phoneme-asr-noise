"""
Step 2: Convert text to phoneme sequences using espeak-ng
Input: data/manifests/{lang}/clean.jsonl
Output: data/manifests/{lang}/clean.jsonl (update ref_phon field)
"""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path


LANG_TO_ESPEAK = {
    "en": "en",
    "fr": "fr",
    "de": "de",
    "es": "es",
}


def text_to_phoneme(text: str, lang: str) -> str:
    espeak_lang = LANG_TO_ESPEAK.get(lang, lang)
    result = subprocess.run(
        [
            "espeak-ng",
            "-v", espeak_lang,
            "-q",
            "--ipa",
            text,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if result.returncode != 0:
        raise RuntimeError(f"espeak-ng error: {result.stderr}")
    phonemes = result.stdout.strip()
    phonemes = " ".join(phonemes.split())
    return phonemes


def add_phonemes_to_manifest(manifest_path: str, lang: str) -> None:
    manifest_path = Path(manifest_path)

    records = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    print(f"[{lang}] Converting text to phonemes for {len(records)} records...")

    for i, record in enumerate(records):
        text = record.get("ref_text", "")
        if not text:
            record["ref_phon"] = ""
            continue
        try:
            phonemes = text_to_phoneme(text, lang)
            record["ref_phon"] = phonemes
        except Exception as e:
            print(f"  [Error] {record['utt_id']}: {e}")
            record["ref_phon"] = ""

        if (i + 1) % 50 == 0:
            print(f"  Processed {i+1}/{len(records)}")

    # Atomic write back
    out_dir = manifest_path.parent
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

    os.replace(tmp_path, str(manifest_path))
    print(f"[{lang}] Phonemes written to: {manifest_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--lang", required=True)
    args = parser.parse_args()
    add_phonemes_to_manifest(args.manifest, args.lang)


if __name__ == "__main__":
    main()