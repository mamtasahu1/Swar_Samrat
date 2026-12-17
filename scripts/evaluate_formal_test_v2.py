import json
import csv
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "outputs/formal_evaluation/whisper_transcriptions_v2.json"
OUTPUT = ROOT / "outputs/formal_evaluation"

with open(INPUT, "r", encoding="utf-8") as f:
    data = json.load(f)

metadata = data["metadata"]
transcriptions = data["transcriptions"]

models = ["swar_samrat_v2"]

def normalize(text):
    text = text.lower()
    cleaned = []
    for char in text:
        if unicodedata.category(char).startswith("P"):
            cleaned.append(" ")
        else:
            cleaned.append(char)
    return " ".join("".join(cleaned).split())

def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (x != y)
            ))
        previous = current
    return previous[-1]

categories = sorted(set(row["category"] for row in metadata.values()))
summary = {}
sample_rows = []

for model in models:
    print(f"\nEvaluating: {model}")
    summary[model] = {}

    for category in categories:
        word_errors = word_total = 0
        char_errors = char_total = 0
        count = 0

        for recording_id, row in metadata.items():
            if recording_id == "2332":
                continue

            if row["category"] != category:
                continue

            prediction = transcriptions[model].get(recording_id)
            if prediction is None:
                continue

            reference = normalize(row["text"])
            hypothesis = normalize(prediction)

            ref_words = reference.split()
            hyp_words = hypothesis.split()

            we = edit_distance(ref_words, hyp_words)
            ce = edit_distance(list(reference), list(hypothesis))

            word_errors += we
            word_total += len(ref_words)
            char_errors += ce
            char_total += len(reference)
            count += 1

            sample_rows.append({
                "model": model,
                "id": recording_id,
                "category": category,
                "reference": row["text"],
                "recognized": prediction,
                "WER": we / max(len(ref_words), 1),
                "CER": ce / max(len(reference), 1)
            })

        wer = word_errors / word_total if word_total else 0
        cer = char_errors / char_total if char_total else 0

        summary[model][category] = {
            "samples": count,
            "WER": wer,
            "CER": cer,
            "word_errors": word_errors,
            "reference_words": word_total,
            "character_errors": char_errors,
            "reference_characters": char_total
        }

        print(
            f"{category}: {count} samples | "
            f"WER: {wer * 100:.2f}% | CER: {cer * 100:.2f}%"
        )

    # Overall micro-averaged scores
    all_values = list(summary[model].values())
    total_we = sum(x["word_errors"] for x in all_values)
    total_words = sum(x["reference_words"] for x in all_values)
    total_ce = sum(x["character_errors"] for x in all_values)
    total_chars = sum(x["reference_characters"] for x in all_values)

    summary[model]["OVERALL"] = {
        "samples": sum(x["samples"] for x in all_values),
        "WER": total_we / total_words if total_words else 0,
        "CER": total_ce / total_chars if total_chars else 0
    }

    print(
        f"OVERALL: {summary[model]['OVERALL']['samples']} samples | "
        f"WER: {summary[model]['OVERALL']['WER'] * 100:.2f}% | "
        f"CER: {summary[model]['OVERALL']['CER'] * 100:.2f}%"
    )

# Save compact summary
summary_file = OUTPUT / "formal_evaluation_v2_summary.txt"

with open(summary_file, "w", encoding="utf-8") as f:
    f.write("SWAR SAMRAT FORMAL TEST EVALUATION\n")
    f.write("=" * 65 + "\n")
    for model in models:
        f.write(f"\n{model.upper()}\n")
        for category, values in summary[model].items():
            f.write(
                f"{category}: Samples={values['samples']}, "
                f"WER={values['WER'] * 100:.2f}%, "
                f"CER={values['CER'] * 100:.2f}%\n"
            )

# Save detailed per-sample results
csv_file = OUTPUT / "formal_evaluation_v2_per_sample.csv"

with open(csv_file, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=sample_rows[0].keys())
    writer.writeheader()
    writer.writerows(sample_rows)

print("\nEvaluation files saved:")
print(summary_file)
print(csv_file)
