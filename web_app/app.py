import os
import gc
import re
import io
import threading
from pathlib import Path

# Keep Hugging Face cache inside the existing project
ROOT = Path(__file__).resolve().parents[1]
os.environ["HF_HOME"] = str(ROOT / "cache" / "huggingface")

import torch
import soundfile as sf

from flask import Flask, request, jsonify, render_template, send_file
from transformers import AutoTokenizer
from parler_tts import ParlerTTSForConditionalGeneration

app = Flask(__name__)

# Model paths
MODEL_PATHS = {
    "Swar Samrat v1": (ROOT / "outputs" / "swar_samrat_v1" if (ROOT / "outputs" / "swar_samrat_v1").exists() else ROOT / "models" / "swar_samrat_v1"),
    "Swar Samrat v2": (ROOT / "outputs" / "swar_samrat_v2" if (ROOT / "outputs" / "swar_samrat_v2").exists() else ROOT / "models" / "swar_samrat_v2"),
}

SAMPLE_RATE = 44100
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32

VOICE_DESCRIPTION = (
    "A clear, medium-pitched voice speaking Nepali clearly "
    "with a natural Nepali accent."
)

# Keep only one model loaded at a time
current_model = None
current_tokenizer = None
current_model_name = None

model_lock = threading.Lock()

# Common Romanized Nepali words used to identify unsupported input
NEPALI_WORDS = {
    "yo", "yaha", "yahaa", "tyo", "tyaha",
    "ma", "hami", "timi", "tapai", "tapaiharu",
    "mero", "hamro", "timro", "usko", "afno",
    "lai", "le", "ko", "ka", "ki", "sanga",
    "bata", "samma", "bhitra", "mathi", "tala",
    "cha", "chha", "chhaina", "chaina", "ho",
    "huncha", "hunchha", "hudaina", "bhayo",
    "gareko", "garna", "garnu", "garchu", "garcha",
    "parcha", "parchha", "pर्छ",
    "pani", "tara", "ra", "ani", "ki",
    "aja", "aaja", "bholi", "hijo",
    "bihana", "beluka", "sanjha",
    "ramro", "narाम्रो", "thik", "sanchai",
    "kasari", "kina", "kahile", "kaha", "kata",
    "ke", "k", "kun", "kasto",
    "pustakalaya", "sombar", "mangalbar",
    "bujhaunu", "parchha", "chhau", "chau",
    "dhanyabad", "namaste", "kripaya",
}

DEVANAGARI_PATTERN = re.compile(r"[\u0900-\u097F]")
LATIN_WORD_PATTERN = re.compile(r"[a-zA-Z]+")


def detect_category(text):
    """Detect supported text categories and reject Romanized Nepali."""

    text = text.strip()

    if not text:
        return None, None

    devanagari_words = DEVANAGARI_PATTERN.findall(text)
    latin_words = LATIN_WORD_PATTERN.findall(text)

    # Devanagari text with English/Latin words is code-mixed
    if devanagari_words:
        if latin_words:
            return "Nepali-English Code-mixed", "Swar Samrat v2"

        return "Devanagari Nepali", "Swar Samrat v2"

    # Latin-script input: distinguish English from Romanized Nepali
    tokens = [word.lower() for word in latin_words]
    nepali_matches = sum(1 for word in tokens if word in NEPALI_WORDS)

    # Two or more Nepali indicators, or one strong indicator
    strong_indicators = {
        "hami", "tapai", "mero", "hamro", "bujhaunu",
        "dhanyabad", "namaste", "pustakalaya",
    }

    if nepali_matches >= 2 or any(
        word in strong_indicators for word in tokens
    ):
        return "Romanized Nepali", "Swar Samrat v2"

    if latin_words:
        return "English", "Swar Samrat v1"

    return None, None


def unload_current_model():
    """Release the previously loaded model before switching checkpoints."""

    global current_model, current_tokenizer, current_model_name
    if current_model is not None:
        del current_model
        current_model = None

    if current_tokenizer is not None:
        del current_tokenizer
        current_tokenizer = None

    current_model_name = None

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_model(model_name):
    """Load and reuse the requested checkpoint."""

    global current_model, current_tokenizer, current_model_name

    if current_model_name == model_name:
        return current_model, current_tokenizer

    unload_current_model()

    model_path = MODEL_PATHS[model_name]

    print(f"Loading {model_name} from {model_path}...")

    if DEVICE == "cuda":
        model = ParlerTTSForConditionalGeneration.from_pretrained(
            str(model_path),
            torch_dtype=DTYPE,
            attn_implementation="eager",
            low_cpu_mem_usage=True,
            device_map="cuda:0",
            local_files_only=True,
        )
    else:
        model = ParlerTTSForConditionalGeneration.from_pretrained(
            str(model_path),
            torch_dtype=DTYPE,
            attn_implementation="eager",
            low_cpu_mem_usage=True,
            local_files_only=True,
        )

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True,
    )

    model.eval()

    current_model = model
    current_tokenizer = tokenizer
    current_model_name = model_name

    print(f"{model_name} loaded successfully.")

    return current_model, current_tokenizer


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({
        "status": "running",
        "device": DEVICE,
        "current_model": current_model_name,
    })


@app.route("/generate", methods=["POST"])
def generate():
    data = request.get_json(silent=True) or {}
    text = data.get("text", "").strip()

    if not text:
        return jsonify({"error": "Please enter some text."}), 400

    if len(text) > 1000:
        return jsonify({"error": "Please keep your text under 1000 characters."}), 400

    category, model_name = detect_category(text)
    print("DEBUG - Received text:", repr(text))
    print("DEBUG - Detected category and model:", category, model_name)

    if category == "Romanized Nepali":
        requested_model = data.get("model", "Swar Samrat v2")

        if requested_model not in ["Swar Samrat v1", "Swar Samrat v2"]:
            return jsonify({"error": "Invalid model selection."}), 400

        model_name = requested_model

    if model_name is None:
        return jsonify({"error": "Unable to detect the text category."}), 400

    try:
        with model_lock:
            model, tokenizer = load_model(model_name)

            description_inputs = tokenizer(
                VOICE_DESCRIPTION,
                return_tensors="pt",
            ).to(DEVICE)

            prompt_inputs = tokenizer(
                text,
                return_tensors="pt",
            ).to(DEVICE)

            with torch.inference_mode():
                audio = model.generate(
                    input_ids=description_inputs.input_ids,
                    attention_mask=description_inputs.attention_mask,
                    prompt_input_ids=prompt_inputs.input_ids,
                    prompt_attention_mask=prompt_inputs.attention_mask,
                )

            audio_array = audio.detach().float().cpu().numpy().squeeze()

            # Keep generated audio in memory; do not save evaluation files
            audio_buffer = io.BytesIO()

            sf.write(
                audio_buffer,
                audio_array,
                SAMPLE_RATE,
                format="WAV",
            )

            audio_buffer.seek(0)

        response = send_file(
            audio_buffer,
            mimetype="audio/wav",
            download_name="speech.wav",
        )

        response.headers["X-Detected-Category"] = category
        response.headers["X-Selected-Model"] = model_name

        return response

    except Exception as error:
        print("Speech generation error:", repr(error))
        return jsonify({
            "error": "Speech generation failed. Please check the server terminal."
        }), 500


if __name__ == "__main__":
    print("Starting Swar Samrat Web App...")
    print("Device:", DEVICE)

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,
        threaded=True,
    )
