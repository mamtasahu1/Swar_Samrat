from pathlib import Path
from openpyxl import load_workbook
from datasets import Dataset, DatasetDict, Audio

ROOT = Path("/home/sunway_iot/Swar_Samrat")
WORKBOOK = ROOT / "data/Project _1_dataset.xlsx"
AUDIO_DIR = ROOT / "data/Project1_Audio_WAV"
OUTPUT = ROOT / "temp/dataset_test"

VOICE_DESCRIPTIONS = {
    "spk01": "A clear, medium-pitched voice speaking Nepali clearly with a natural Nepali accent.",
    "spk02": "A clear voice speaking Nepali at a slightly slower, natural pace.",
    "spk03": "A male voice speaking Nepali with a naturally hoarse vocal quality.",
    "spk04": "A high-pitched voice speaking Nepali at a slightly fast pace.",
}

wb = load_workbook(WORKBOOK, read_only=True, data_only=True)
ws = wb["Sheet1"]

headers = [cell.value for cell in next(ws.iter_rows(min_row=1, max_row=1))]
headers = headers[:8]

records = []

for row in ws.iter_rows(min_row=2, values_only=True):
    row = row[:8]
    record = dict(zip(headers, row))

    if record["Id"] is None:
        continue

    speaker = record["Speaker"]
    audio_path = AUDIO_DIR / record["audio"]

    records.append({
        "id": int(record["Id"]),
        "text": record["pronunciation"],
        "speaker": speaker,
        "description": VOICE_DESCRIPTIONS[speaker],
        "audio": str(audio_path),
        "category": record["category"],
        "split": record["split"],
    })

    if len(records) == 10:
        break

wb.close()

for record in records:
    if not Path(record["audio"]).is_file():
        raise FileNotFoundError(record["audio"])

dataset = Dataset.from_list(records)
dataset = dataset.cast_column("audio", Audio(sampling_rate=44100))

test_dataset = DatasetDict({"train": dataset})
test_dataset.save_to_disk(str(OUTPUT))

print("\nTest dataset created:", OUTPUT)
print("Records:", len(test_dataset["train"]))
print("Columns:", test_dataset["train"].column_names)
print("\nFirst record:")
print({k: v for k, v in test_dataset["train"][0].items() if k != "audio"})
print("\nDataset saved successfully.")
