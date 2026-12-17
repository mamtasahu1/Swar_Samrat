import os
import torch
import soundfile as sf
from pathlib import Path
from transformers import AutoTokenizer
from parler_tts import ParlerTTSForConditionalGeneration

ROOT = Path("/home/sunway_iot/Swar_Samrat")
MODEL_PATH = ROOT / "outputs" / "swar_samrat_v1"
OUTPUT_DIR = ROOT / "outputs" / "audio_samples"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

os.environ["HF_HOME"] = str(ROOT / "cache" / "huggingface")

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32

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

description = "A clear, medium-pitched voice speaking Nepali clearly with a natural Nepali accent."
text = "नमस्कार, आज हामी नेपाली भाषामा कृत्रिम बुद्धिमत्ताको बारेमा कुरा गर्नेछौँ।"

description_inputs = tokenizer(
    description,
    return_tensors="pt"
).to(device)

prompt_inputs = tokenizer(
    text,
    return_tensors="pt"
).to(device)

print("Generating speech...")

with torch.no_grad():
    audio = model.generate(
        input_ids=description_inputs.input_ids,
        attention_mask=description_inputs.attention_mask,
        prompt_input_ids=prompt_inputs.input_ids,
        prompt_attention_mask=prompt_inputs.attention_mask
    )

audio_array = audio.detach().float().cpu().numpy().squeeze()

output_file = OUTPUT_DIR / "swar_samrat_nepali_test.wav"

sf.write(
    str(output_file),
    audio_array,
    44100
)

print(f"Audio saved: {output_file}")
print(f"Audio shape: {audio_array.shape}")
print("Speech generation completed.")
