"""
Step 2: Convert text to phonemes using espeak-ng
Input:  data/manifests/{lang}/clean.jsonl
Output: data/manifests/{lang}/clean_phon.jsonl (new file with ref_phon filled)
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
        ["espeak-ng", "-v", espeak_lang, "-q", "--ipa", text],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if result.returncode != 0:
        raise RuntimeError(f"espeak-ng error: {result.stderr}")
    phonemes = " ".join(result.stdout.strip().split())
    return phonemes


def add_phonemes_to_manifest(input_path: str, output_path: str, lang: str) -> None:
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    records = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    print(f"[{lang}] Converting {len(records)} records to phonemes...")

    for i, record in enumerate(records):
        text = record.get("ref_text", "")
        if not text:
            record["ref_phon"] = ""
            continue
        try:
            record["ref_phon"] = text_to_phoneme(text, lang)
        except Exception as e:
            print(f"  [ERROR] {record['utt_id']}: {e}")
            record["ref_phon"] = ""

        if (i + 1) % 50 == 0:
            print(f"  Processed {i+1}/{len(records)}")

    # Atomic write to output file
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8",
        dir=output_path.parent, suffix=".tmp", delete=False,
    ) as tmp_f:
        tmp_path = tmp_f.name
        for record in records:
            tmp_f.write(json.dumps(record, ensure_ascii=False) + "\n")

    os.replace(tmp_path, str(output_path))
    print(f"[{lang}] Phonemes written to: {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--lang", required=True)
    args = parser.parse_args()
    add_phonemes_to_manifest(args.input, args.output, args.lang)


if __name__ == "__main__":
    main()