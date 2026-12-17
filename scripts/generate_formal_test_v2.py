import json
import torch
import soundfile as sf
from pathlib import Path
from datasets import load_from_disk
from transformers import AutoTokenizer
from parler_tts import ParlerTTSForConditionalGeneration

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "data" / "raw_dataset"
MODEL_PATH = ROOT / "outputs" / "swar_samrat_v2"
OUTPUT_DIR = ROOT / "outputs" / "formal_evaluation" / "swar_samrat_v2"

SAMPLE_RATE = 44100
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32

def main():
    print("Loading test dataset...")
    dataset = load_from_disk(str(DATASET_PATH))
    test_data = dataset["test"]

    if len(test_data) != 499:
        raise ValueError(f"Expected 499 test samples, found {len(test_data)}")

    print(f"Test samples: {len(test_data)}")
    print(f"Loading v2 model from: {MODEL_PATH}")

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_PATH),
        local_files_only=True
    )

    model = ParlerTTSForConditionalGeneration.from_pretrained(
        str(MODEL_PATH),
        torch_dtype=DTYPE,
        attn_implementation="eager",
        local_files_only=True
    ).to(DEVICE)

    model.eval()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for index, row in enumerate(test_data):
        sample_id = str(row["id"])
        output_path = OUTPUT_DIR / f"{sample_id}.wav"

        if output_path.exists():
            print(f"[{index + 1}/499] Skipping existing sample {sample_id}")
            continue

        description = row["description"]
        text = row["text"]

        description_inputs = tokenizer(
            description,
            return_tensors="pt"
        ).to(DEVICE)

        prompt_inputs = tokenizer(
            text,
            return_tensors="pt"
        ).to(DEVICE)

        with torch.no_grad():
            audio = model.generate(
                input_ids=description_inputs.input_ids,
                attention_mask=description_inputs.attention_mask,
                prompt_input_ids=prompt_inputs.input_ids,
                prompt_attention_mask=prompt_inputs.attention_mask
            )

        audio_array = audio.cpu().float().numpy().squeeze()

        sf.write(
            str(output_path),
            audio_array,
            SAMPLE_RATE
        )

        print(f"[{index + 1}/499] Generated sample {sample_id}")

    print("\nV2 formal test generation completed.")
    print(f"Output directory: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
