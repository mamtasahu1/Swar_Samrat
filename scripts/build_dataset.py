from pathlib import Path
from openpyxl import load_workbook
from datasets import Dataset, DatasetDict

ROOT = Path(__file__).resolve().parents[1]
WORKBOOK = ROOT / "data/Project _1_dataset.xlsx"
AUDIO_DIR = ROOT / "data/Project1_Audio_WAV"
OUTPUT = ROOT / "data/raw_dataset"

VOICE_DESCRIPTIONS = {
    "spk01": "A clear, medium-pitched voice speaking Nepali clearly with a natural Nepali accent.",
    "spk02": "A clear voice speaking Nepali at a slightly slower, natural pace.",
    "spk03": "A male voice speaking Nepali with a naturally hoarse vocal quality.",
    "spk04": "A high-pitched voice speaking Nepali at a slightly fast pace.",
}

SPLIT_MAP = {
    "train": "train",
    "validation": "validation",
    "test": "test",
}

if OUTPUT.exists():
    raise FileExistsError(
        f"{OUTPUT} already exists. Not overwriting existing data."
    )

wb = load_workbook(WORKBOOK, read_only=True, data_only=True)
ws = wb["Sheet1"]

headers = [cell.value for cell in next(
    ws.iter_rows(min_row=1, max_row=1)
)]
headers = headers[:8]

records = {
    "train": [],
    "validation": [],
    "test": [],
}

seen_ids = set()
seen_audio = set()
errors = []

for row_number, row in enumerate(
    ws.iter_rows(min_row=2, values_only=True), start=2
):
    values = row[:8]
    record = dict(zip(headers, values))

    if record["Id"] is None:
        continue

    try:
        recording_id = int(record["Id"])
        speaker = record["Speaker"]
        filename = str(record["audio"])
        transcript = record["pronunciation"]
        category = record["category"]
        original_split = record["split"]

        if recording_id in seen_ids:
            raise ValueError(f"Duplicate ID: {recording_id}")

        if filename in seen_audio:
            raise ValueError(f"Duplicate audio filename: {filename}")

        if speaker not in VOICE_DESCRIPTIONS:
            raise ValueError(f"Unknown speaker: {speaker}")

        if original_split not in SPLIT_MAP:
            raise ValueError(f"Unknown split: {original_split}")

        if not transcript or not str(transcript).strip():
            raise ValueError("Empty pronunciation transcript")

        audio_path = (AUDIO_DIR / filename).resolve()

        if not audio_path.is_file():
            raise FileNotFoundError(audio_path)

        records[SPLIT_MAP[original_split]].append({
            "id": recording_id,
            "text": str(transcript).strip(),
            "description": VOICE_DESCRIPTIONS[speaker],
            "audio": str(audio_path),
            "speaker": speaker,
            "category": category,
            "split": original_split,
        })

        seen_ids.add(recording_id)
        seen_audio.add(filename)

    except Exception as exc:
        errors.append(f"Excel row {row_number}: {exc}")

wb.close()

if errors:
    print("DATASET VALIDATION FAILED:")
    for error in errors[:30]:
        print(error)
    raise RuntimeError(f"{len(errors)} validation error(s) found.")

expected = {
    "train": 4001,
    "validation": 500,
    "test": 499,
}

for split, expected_count in expected.items():
    actual = len(records[split])
    print(f"{split}: {actual} records")
    if actual != expected_count:
        raise ValueError(
            f"{split}: expected {expected_count}, found {actual}"
        )

if len(seen_ids) != 5000 or seen_ids != set(range(1, 5001)):
    raise ValueError("IDs are missing, duplicated, or outside 1–5000.")

dataset = DatasetDict({
    split: Dataset.from_list(items)
    for split, items in records.items()
})

dataset.save_to_disk(str(OUTPUT))

print("\nDataset successfully created.")
print("Location:", OUTPUT)
print("Total records:", sum(len(dataset[s]) for s in dataset))
print("Columns:", dataset["train"].column_names)
print("Audio column type:", dataset["train"].features["audio"])
print("\nOriginal WAV files were not copied or modified.")
