import os
import json
import torch
from pathlib import Path
from datasets import load_from_disk
from transformers import pipeline

ROOT = Path("/home/sunway_iot/Swar_Samrat")

os.environ["HF_HOME"] = str(ROOT / "cache" / "huggingface")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

DATASET_PATH = ROOT / "data" / "raw_dataset"
AUDIO_ROOT = ROOT / "outputs" / "formal_evaluation"
OUTPUT_FILE = AUDIO_ROOT / "whisper_transcriptions.json"

# Load only the metadata columns; audio decoding is unnecessary.
dataset = load_from_disk(str(DATASET_PATH))
test = dataset["test"].select_columns(
    ["id", "text", "speaker", "category", "split"]
)

assert len(test) == 499, f"Expected 499 test rows, found {len(test)}"

metadata = {
    str(row["id"]): {
        "text": row["text"],
        "speaker": row["speaker"],
        "category": row["category"],
        "split": row["split"],
    }
    for row in test
}

# Nepali-containing categories use Nepali ASR.
def get_language(category):
    if category == "English":
        return "en"
    return "ne"

# Resume from previously saved transcriptions if interrupted.
if OUTPUT_FILE.exists():
    with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
        results = json.load(f)
else:
    results = {
        "metadata": metadata,
        "transcriptions": {
            "original": {},
            "swar_samrat_v1": {}
        }
    }

results["metadata"] = metadata
results.setdefault("transcriptions", {})
results["transcriptions"].setdefault("original", {})
results["transcriptions"].setdefault("swar_samrat_v1", {})

print("Loading Whisper Large-v3...")

asr = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-large-v3",
    device=0 if torch.cuda.is_available() else -1,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    model_kwargs={"local_files_only": True}
)

def save_results():
    temp_file = OUTPUT_FILE.with_suffix(".tmp")
    with open(temp_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    temp_file.replace(OUTPUT_FILE)

total = 998
completed = sum(
    len(results["transcriptions"][name])
    for name in ["original", "swar_samrat_v1"]
)

for model_name in ["original", "swar_samrat_v1"]:

    for row in test:
        recording_id = str(row["id"])

        # Skip transcriptions already completed.
        if recording_id in results["transcriptions"][model_name]:
            continue

        audio_path = AUDIO_ROOT / model_name / f"{recording_id}.wav"

        if not audio_path.exists():
            print(f"ERROR: Missing audio: {audio_path}")
            continue

        language = get_language(row["category"])

        print(
            f"\n[{completed + 1}/{total}] "
            f"{model_name} | ID {recording_id} | "
            f"{row['category']}",
            flush=True
        )

        try:
            output = asr(
                str(audio_path),
                generate_kwargs={
                    "language": language,
                    "task": "transcribe"
                }
            )

            recognized = output["text"].strip()

            results["transcriptions"][model_name][recording_id] = recognized
            completed += 1

            save_results()

            print("Recognized:", recognized, flush=True)

        except Exception as error:
            print(f"ERROR on ID {recording_id}: {error}", flush=True)

    print(f"\nCompleted model: {model_name}")

save_results()

print("\n" + "=" * 60)
print("FORMAL TEST TRANSCRIPTION FINISHED")
print("Original:", len(results["transcriptions"]["original"]), "/ 499")
print("Swar Samrat v1:", len(results["transcriptions"]["swar_samrat_v1"]), "/ 499")
print("Total:", completed, "/", total)
print("Saved to:", OUTPUT_FILE)
print("=" * 60)
