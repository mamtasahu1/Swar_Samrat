import os
import json
import torch
import soundfile as sf
from pathlib import Path
from datasets import load_from_disk
from transformers import AutoTokenizer
from parler_tts import ParlerTTSForConditionalGeneration

ROOT = Path("/home/sunway_iot/Swar_Samrat")

os.environ["HF_HOME"] = str(ROOT / "cache" / "huggingface")

TEST_OUTPUT = ROOT / "outputs" / "formal_evaluation"
DATASET_PATH = ROOT / "data" / "raw_dataset"

BASE_MODEL = ROOT / "models" / "indic-parler-tts"
FINETUNED_MODEL = ROOT / "outputs" / "swar_samrat_v1"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32

SAMPLE_RATE = 44100

dataset = load_from_disk(str(DATASET_PATH))
test = dataset["test"]

assert len(test) == 499, f"Expected 499 test rows, found {len(test)}"

TEST_OUTPUT.mkdir(parents=True, exist_ok=True)

metadata = []

for row in test:
    metadata.append({
        "id": row["id"],
        "text": row["text"],
        "speaker": row["speaker"],
        "category": row["category"],
        "split": row["split"],
        "description": row["description"],
    })

with open(TEST_OUTPUT / "test_metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, ensure_ascii=False, indent=2)

def generate_for_model(model_path, model_name):
    output_dir = TEST_OUTPUT / model_name
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 60}")
    print(f"Loading model: {model_name}")
    print(f"{'=' * 60}")

    model = ParlerTTSForConditionalGeneration.from_pretrained(
        str(model_path),
        torch_dtype=DTYPE,
        attn_implementation="eager",
        local_files_only=True
    ).to(DEVICE)

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True
    )

    model.eval()

    for index, row in enumerate(test):
        recording_id = row["id"]
        output_file = output_dir / f"{recording_id}.wav"

        if output_file.exists():
            print(f"[{index + 1}/499] ID {recording_id} already exists, skipping.")
            continue

        description_inputs = tokenizer(
            row["description"],
            return_tensors="pt"
        ).to(DEVICE)

        prompt_inputs = tokenizer(
            row["text"],
            return_tensors="pt"
        ).to(DEVICE)

        with torch.no_grad():
            audio = model.generate(
                input_ids=description_inputs.input_ids,
                attention_mask=description_inputs.attention_mask,
                prompt_input_ids=prompt_inputs.input_ids,
                prompt_attention_mask=prompt_inputs.attention_mask
            )

        audio_array = audio.detach().float().cpu().numpy().squeeze()

        sf.write(
            str(output_file),
            audio_array,
            SAMPLE_RATE
        )

        print(f"[{index + 1}/499] Generated ID {recording_id}")

    del model
    del tokenizer

    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    print(f"\nCompleted: {model_name}")

generate_for_model(BASE_MODEL, "original")
generate_for_model(FINETUNED_MODEL, "swar_samrat_v1")

print("\n" + "=" * 60)
print("FORMAL TEST AUDIO GENERATION COMPLETED")
print("Output:", TEST_OUTPUT)
print("=" * 60)
