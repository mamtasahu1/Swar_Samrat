import torch
import json
from pathlib import Path
from transformers import pipeline

root = Path("/home/sunway_iot/Swar_Samrat")
audio_root = root / "outputs/audio_samples/full_model_comparison"
output_file = root / "outputs/audio_samples/full_model_comparison/whisper_transcriptions.json"

print("Loading Whisper Large-v3...")
asr = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-large-v3",
    device=0 if torch.cuda.is_available() else -1,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
)

samples = {
    "01_devanagari": "ne",
    "02_romanized": "ne",
    "03_english": "en",
    "04_code_mixed": "ne",
}

results = {}

for model_name in ["original", "swar_samrat_v1"]:
    results[model_name] = {}

    for sample_name, language in samples.items():
        audio_path = audio_root / model_name / f"{sample_name}.wav"

        print(f"\nTranscribing: {model_name} / {sample_name}")

        result = asr(
            str(audio_path),
            generate_kwargs={
                "language": language,
                "task": "transcribe"
            }
        )

        text = result["text"].strip()
        results[model_name][sample_name] = text

        print("Recognized:", text)

output_file.parent.mkdir(parents=True, exist_ok=True)
with open(output_file, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print("\n" + "=" * 50)
print("ALL 8 SAMPLES TRANSCRIBED")
print("Saved to:", output_file)
print("=" * 50)
