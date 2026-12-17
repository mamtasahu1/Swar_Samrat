import os
import torch
import soundfile as sf
from pathlib import Path
from transformers import AutoTokenizer
from parler_tts import ParlerTTSForConditionalGeneration

ROOT = Path("/home/sunway_iot/Swar_Samrat")
BASE_MODEL = ROOT / "models" / "indic-parler-tts"
FINE_TUNED_MODEL = ROOT / "outputs" / "swar_samrat_v1"

OUTPUT_DIR = ROOT / "outputs" / "audio_samples" / "full_model_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

os.environ["HF_HOME"] = str(ROOT / "cache" / "huggingface")

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32

description = (
    "A clear, medium-pitched voice speaking Nepali clearly "
    "with a natural Nepali accent."
)

sentences = {
    "01_devanagari": "नमस्कार, आज म कलेज जानुअघि केही काम पूरा गर्न चाहन्छु।",
    "02_romanized": "Namaskar, aaja ma college janu agi kehi kaam pura garna chahanchu.",
    "03_english": "Hello, I want to finish some work before going to college today.",
    "04_code_mixed": "नमस्कार, आज म college जानुअघि मेरो assignment complete गर्न चाहन्छु।",
}

tokenizer = AutoTokenizer.from_pretrained(
    str(FINE_TUNED_MODEL),
    local_files_only=True
)

description_inputs = tokenizer(description, return_tensors="pt").to(device)

models = [
    ("original", BASE_MODEL),
    ("swar_samrat_v1", FINE_TUNED_MODEL),
]

for model_name, model_path in models:

    print(f"\nLoading {model_name}...")

    model = ParlerTTSForConditionalGeneration.from_pretrained(
        str(model_path),
        torch_dtype=dtype,
        attn_implementation="eager",
        local_files_only=True
    ).to(device)

    model.eval()

    model_output_dir = OUTPUT_DIR / model_name
    model_output_dir.mkdir(parents=True, exist_ok=True)

    for category, sentence in sentences.items():

        print(f"\nGenerating {model_name} - {category}")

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

        output_file = model_output_dir / f"{category}.wav"

        sf.write(str(output_file), audio_array, 44100)

        print(f"Saved: {output_file}")

    del model

    if device == "cuda":
        torch.cuda.empty_cache()

print("\nAll 8 comparison samples generated successfully!")
