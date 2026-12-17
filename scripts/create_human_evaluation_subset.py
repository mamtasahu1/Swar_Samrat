import json
import random
from collections import defaultdict, Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/formal_evaluation/human_evaluation"
METADATA = ROOT / "outputs/formal_evaluation/test_metadata.json"

CATEGORIES = [
    "Devanagari Nepali",
    "English",
    "Nepali-English Code-mixed",
    "Romanized Nepali",
]

SEED = 20261129
EXCLUDED_IDS = {"2332"}

random.seed(SEED)

with open(METADATA, encoding="utf-8") as f:
    data = json.load(f)

# Keep one available recording per unique sentence.
grouped = defaultdict(lambda: defaultdict(list))

for item in data:
    if str(item["id"]) in EXCLUDED_IDS:
        continue
    grouped[item["category"]][item["text"]].append(item)

selected = []

for category in CATEGORIES:
    sentences = grouped[category]

    if len(sentences) < 20:
        raise ValueError(f"Not enough unique sentences in {category}")

    # Randomize unique sentences, then assign speakers as evenly as possible.
    sentence_items = list(sentences.items())
    random.shuffle(sentence_items)

    speaker_counts = Counter()
    category_selected = []

    for text, recordings in sentence_items:
        if len(category_selected) == 20:
            break

        # Prefer the least-used speaker among recordings available
        # for this sentence. Randomize ties for reproducibility.
        recordings = recordings[:]
        random.shuffle(recordings)
        recordings.sort(key=lambda x: speaker_counts[x["speaker"]])

        chosen = recordings[0]
        category_selected.append(chosen)
        speaker_counts[chosen["speaker"]] += 1

    selected.extend(category_selected)

OUTPUT.mkdir(parents=True, exist_ok=True)

manifest = {
    "seed": SEED,
    "excluded_ids": sorted(EXCLUDED_IDS),
    "total_sentences": len(selected),
    "categories": CATEGORIES,
    "samples": selected,
}

manifest_path = OUTPUT / "selected_80_metadata.json"
with open(manifest_path, "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)

print("Selection created successfully.")
print(f"Total unique sentences: {len(selected)}")
print(f"Manifest: {manifest_path}")

for category in CATEGORIES:
    rows = [x for x in selected if x["category"] == category]
    counts = Counter(x["speaker"] for x in rows)
    print(f"\n{category}: {len(rows)} sentences")
    print("Speaker distribution:", dict(sorted(counts.items())))
