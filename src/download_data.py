"""
Download a small subset (50 samples) of LibriSpeech test data from HuggingFace
Using soundfile for decoding; does not rely on torchcodec or FFmpeg
"""

from datasets import load_dataset, Audio
import soundfile as sf
import numpy as np
from pathlib import Path


def download_librispeech(lang: str, num_samples: int = 50):
    print(f"Starting download of {num_samples} {lang} samples...")

    if lang == "en":
        ds = load_dataset(
            "librispeech_asr",
            "clean",
            split="test",
            streaming=True,
            data_files={"test": "clean/test/0000.parquet"},
        )
        text_field = "text"
    elif lang == "fr":
        ds = load_dataset(
            "facebook/multilingual_librispeech",
            "french",
            split="test",
            streaming=True,
        )
        text_field = "transcript"
    else:
        raise ValueError(f"Unsupported language: {lang}")

    # Key: use soundfile for decoding instead of torchcodec
    ds = ds.cast_column("audio", Audio(decode=False))

    wav_dir = Path(f"data/raw/{lang}/wav")
    wav_dir.mkdir(parents=True, exist_ok=True)
    tsv_path = Path(f"data/raw/{lang}/transcripts.tsv")

    transcripts = []
    count = 0

    for item in ds:
        if count >= num_samples:
            break

        # The audio field is raw bytes; decode with soundfile
        audio_bytes = item["audio"]["bytes"]
        import io
        signal, sr = sf.read(io.BytesIO(audio_bytes))
        signal = np.array(signal, dtype=np.float32)

        if signal.ndim > 1:
            signal = signal.mean(axis=1)

        stem = f"ls_{count:05d}"
        wav_path = wav_dir / f"{stem}.wav"
        sf.write(str(wav_path), signal, sr)

        text = str(item[text_field]).strip()
        transcripts.append(f"{stem}\t{text}")
        print(f"  [{count+1}/{num_samples}] {stem}.wav | {text[:50]}")
        count += 1

    with open(tsv_path, "w", encoding="utf-8") as f:
        f.write("\n".join(transcripts) + "\n")

    print(f"\n[{lang}] Done! {len(transcripts)} samples saved to data/raw/{lang}/")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", default="en")
    parser.add_argument("--num-samples", type=int, default=50)
    args = parser.parse_args()
    download_librispeech(args.lang, args.num_samples)