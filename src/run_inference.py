"""
Step 4: Run phoneme ASR inference using wav2vec2 model
Input: data/manifests/{lang}/clean.jsonl or noisy/snr_x.jsonl
Output: data/predictions/{lang}/clean.jsonl or snr_x.jsonl
"""

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

MODEL_NAME = "facebook/wav2vec2-lv-60-espeak-cv-ft"
TARGET_SR = 16000

# Tell phonemizer where espeak-ng is installed
from phonemizer.backend import EspeakBackend
EspeakBackend.set_library(r"C:\Program Files\eSpeak NG\libespeak-ng.dll")

def load_model(model_name: str):
    print(f"Loading model: {model_name}")
    processor = Wav2Vec2Processor.from_pretrained(model_name)
    model = Wav2Vec2ForCTC.from_pretrained(model_name)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    print(f"Using device: {device}")
    return processor, model, device


def resample_if_needed(signal: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    if sr == target_sr:
        return signal
    import torchaudio
    signal_tensor = torch.from_numpy(signal).float().unsqueeze(0)
    resampler = torchaudio.transforms.Resample(sr, target_sr)
    return resampler(signal_tensor).squeeze(0).numpy()


def predict_phonemes(
    wav_path: str,
    processor,
    model,
    device: str,
    target_sr: int = TARGET_SR,
) -> str:
    signal, sr = sf.read(wav_path)
    if signal.ndim > 1:
        signal = signal.mean(axis=1)
    signal = resample_if_needed(signal, sr, target_sr)

    inputs = processor(
        signal,
        sampling_rate=target_sr,
        return_tensors="pt",
        padding=True,
    )
    input_values = inputs.input_values.to(device)

    with torch.no_grad():
        logits = model(input_values).logits

    predicted_ids = torch.argmax(logits, dim=-1)
    transcription = processor.batch_decode(predicted_ids)[0]
    return transcription.strip()


def run_inference_on_manifest(
    manifest_path: str,
    output_path: str,
    model_name: str = MODEL_NAME,
    target_sr: int = TARGET_SR,
) -> None:
    processor, model, device = load_model(model_name)

    records = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    print(f"Starting inference on {len(records)} records...")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pred_records = []
    for i, record in enumerate(records):
        wav_path = record["wav_path"]
        try:
            pred_phon = predict_phonemes(wav_path, processor, model, device, target_sr)
        except Exception as e:
            print(f"  [ERROR] {record['utt_id']}: {e}")
            pred_phon = ""

        pred_record = dict(record)
        pred_record["pred_phon"] = pred_phon
        pred_records.append(pred_record)

        if (i + 1) % 10 == 0:
            print(f"  Processed {i+1}/{len(records)}")

    # Atomic write: write to temp file first, then rename
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=out_path.parent,
        suffix=".tmp",
        delete=False,
    ) as tmp_f:
        tmp_path = tmp_f.name
        for record in pred_records:
            tmp_f.write(json.dumps(record, ensure_ascii=False) + "\n")

    os.replace(tmp_path, str(out_path))
    print(f"Prediction results written to: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--target-sr", type=int, default=TARGET_SR)
    args = parser.parse_args()

    run_inference_on_manifest(
        manifest_path=args.manifest,
        output_path=args.output,
        model_name=args.model,
        target_sr=args.target_sr,
    )


if __name__ == "__main__":
    main()