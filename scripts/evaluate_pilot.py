import json
import re
import unicodedata
from pathlib import Path

root = Path("/home/sunway_iot/Swar_Samrat")
folder = root / "outputs/audio_samples/full_model_comparison"

with open(folder / "whisper_transcriptions.json", encoding="utf-8") as f:
    predictions = json.load(f)

references = {
    "01_devanagari": "नमस्कार आज म कलेज जानुअघि केही काम पूरा गर्न चाहन्छु",
    "02_romanized": "नमस्कार आज म कलेज जानु अघि केही काम पूरा गर्न चाहन्छु",
    "03_english": "Hello I want to finish some work before going to college today",
    "04_code_mixed": "नमस्कार आज म college जानुअघि मेरो assignment complete गर्न चाहन्छु",
}

def normalize(text):
    text = unicodedata.normalize("NFKC", text.lower())
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())

def distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        curr = [i]
        for j, y in enumerate(b, 1):
            curr.append(min(
                curr[j-1] + 1,
                prev[j] + 1,
                prev[j-1] + (x != y)
            ))
        prev = curr
    return prev[-1]

def wer(reference, hypothesis):
    r = normalize(reference).split()
    h = normalize(hypothesis).split()
    return distance(r, h) / max(len(r), 1) * 100

def cer(reference, hypothesis):
    r = normalize(reference).replace(" ", "")
    h = normalize(hypothesis).replace(" ", "")
    return distance(r, h) / max(len(r), 1) * 100

print("\nPILOT EVALUATION: ORIGINAL vs SWAR SAMRAT v1")
print("=" * 75)

for category, reference in references.items():
    print(f"\nCategory: {category}")
    print(f"Reference: {reference}")

    for model in ["original", "swar_samrat_v1"]:
        hypothesis = predictions[model][category]
        print(f"\n{model}")
        print(f"Prediction: {hypothesis}")
        print(f"WER: {wer(reference, hypothesis):.2f}%")
        print(f"CER: {cer(reference, hypothesis):.2f}%")

print("\n" + "=" * 75)
print("Pilot scores only. This is not the formal test-set evaluation.")
