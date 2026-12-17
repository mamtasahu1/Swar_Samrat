import torch
import soundfile as sf
from pathlib import Path
from transformers import AutoTokenizer
from parler_tts import ParlerTTSForConditionalGeneration

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "swar_samrat_v2"
OUTPUT_DIR = ROOT / "outputs" / "audio_samples"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

device = "cpu"

print("Loading Swar Samrat v2...", flush=True)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

model = ParlerTTSForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    local_files_only=True,
    attn_implementation="eager",
    low_cpu_mem_usage=True,
    device_map="cpu"
)

model.eval()

description = (
    "A clear, medium-pitched voice speaking Nepali "
    "clearly with a natural Nepali accent."
)

text = "नमस्कार, आज हामी नेपाली भाषामा कुरा गर्नेछौँ।"

description_inputs = tokenizer(
    description,
    return_tensors="pt"
)

prompt_inputs = tokenizer(
    text,
    return_tensors="pt"
)

print("Generating speech. Please wait...", flush=True)

with torch.inference_mode():
    audio = model.generate(
        input_ids=description_inputs.input_ids,
        attention_mask=description_inputs.attention_mask,
        prompt_input_ids=prompt_inputs.input_ids,
        prompt_attention_mask=prompt_inputs.attention_mask
    )

audio_array = audio.detach().float().cpu().numpy().squeeze()

output_file = OUTPUT_DIR / "swar_samrat_v2_local_test.wav"

sf.write(str(output_file), audio_array, 44100)

print("SPEECH GENERATION SUCCESSFUL!")
print("Saved:", output_file)
print("Audio shape:", audio_array.shape)
