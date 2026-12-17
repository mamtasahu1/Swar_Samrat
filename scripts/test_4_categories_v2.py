import os
import torch
import soundfile as sf
from pathlib import Path
from transformers import AutoTokenizer
from parler_tts import ParlerTTSForConditionalGeneration

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "outputs" / "swar_samrat_v2"
OUTPUT_DIR = ROOT / "outputs" / "audio_samples" / "four_category_test_v2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

os.environ["HF_HOME"] = str(ROOT / "cache" / "huggingface")

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32

description = "A clear, medium-pitched voice speaking Nepali clearly with a natural Nepali accent."

samples = {
    "01_devanagari_nepali": "नमस्कार, आज म कलेज जानुअघि केही काम पूरा गर्न चाहन्छु।",
    "02_romanized_nepali": "Namaskar, aaja ma college janu agi kehi kaam pura garna chahanchu.",
    "03_english": "Hello, I want to finish some work before going to college today.",
    "04_code_mixed": "नमस्कार, आज म college जानुअघि मेरो assignment complete गर्न चाहन्छु।"
}

print("Loading Swar Samrat v1...")

model = ParlerTTSForConditionalGeneration.from_pretrained(
    str(MODEL_PATH),
    torch_dtype=dtype,
    attn_implementation="eager",
    local_files_only=True
).to(device)

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_PATH),
    local_files_only=True
)

model.eval()

description_inputs = tokenizer(
    description,
    return_tensors="pt"
).to(device)

for name, sentence in samples.items():
    print(f"\nGenerating: {name}")

    prompt_inputs = tokenizer(
        sentence,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        audio = model.generate(
            input_ids=description_inputs.input_ids,
            attention_mask=description_inputs.attention_mask,
            prompt_input_ids=prompt_inputs.input_ids,
            prompt_attention_mask=prompt_inputs.attention_mask
        )

    audio_array = audio.detach().float().cpu().numpy().squeeze()

    output_file = OUTPUT_DIR / f"{name}.wav"

    sf.write(str(output_file), audio_array, 44100)

    print(f"Saved: {output_file}")

print("\nAll four category samples generated successfully!")
