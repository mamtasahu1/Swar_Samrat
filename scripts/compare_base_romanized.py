import os
import torch
import soundfile as sf
from pathlib import Path
from transformers import AutoTokenizer
from parler_tts import ParlerTTSForConditionalGeneration

ROOT = Path("/home/sunway_iot/Swar_Samrat")
os.environ["HF_HOME"] = str(ROOT / "cache" / "huggingface")

MODEL_PATH = ROOT / "models" / "indic-parler-tts"
OUTPUT_DIR = ROOT / "outputs" / "romanized_experiments" / "base_model"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32
SAMPLE_RATE = 44100

TEXT = "Samudaya le bihanko samaya sadupayog gardai aajako kaam pura garyo."
DESCRIPTION = "A clear, medium-pitched voice speaking Nepali clearly with a natural Nepali accent."

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading original base model...")

model = ParlerTTSForConditionalGeneration.from_pretrained(
    str(MODEL_PATH),
    torch_dtype=DTYPE,
    attn_implementation="eager",
    local_files_only=True
).to(DEVICE)

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_PATH),
    local_files_only=True
)

model.eval()

description_inputs = tokenizer(
    DESCRIPTION,
    return_tensors="pt"
).to(DEVICE)

prompt_inputs = tokenizer(
    TEXT,
    return_tensors="pt"
).to(DEVICE)

print("Generating base-model audio at temperature 0.7...")

with torch.no_grad():
    audio = model.generate(
        input_ids=description_inputs.input_ids,
        attention_mask=description_inputs.attention_mask,
        prompt_input_ids=prompt_inputs.input_ids,
        prompt_attention_mask=prompt_inputs.attention_mask,
        do_sample=True,
        temperature=0.7,
        top_k=50
    )

audio_array = audio.detach().float().cpu().numpy().squeeze()

output_file = OUTPUT_DIR / "base_temperature_0.7.wav"

sf.write(str(output_file), audio_array, SAMPLE_RATE)

print(f"\nSaved: {output_file}")
print(f"Duration: {len(audio_array) / SAMPLE_RATE:.2f} seconds")
print("Base-model comparison completed.")
