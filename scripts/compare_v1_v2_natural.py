
import os
from pathlib import Path

import torch
import soundfile as sf
from transformers import AutoTokenizer
from parler_tts import ParlerTTSForConditionalGeneration

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "outputs" / "natural_v1_v2_comparison"

os.environ["HF_HOME"] = str(ROOT / "cache" / "huggingface")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

DESCRIPTION = (
    "A clear, medium-pitched voice speaking Nepali clearly "
    "with a natural Nepali accent."
)

SAMPLES = {
    "devanagari": [
        "आज बिहान कलेज जाने तयारी गर्दा मैले आफ्नो सबै आवश्यक कागजात र किताबहरू झोलामा राख्न बिर्सिएँ।",
        "हाम्रो कलेजमा अर्को हप्ता आयोजना हुन लागेको कार्यक्रममा विद्यार्थीहरूले आफ्नो सिर्जनात्मक परियोजना प्रस्तुत गर्नेछन्।",
        "प्रविधिको सही प्रयोग गर्न सकेमा हामीले दैनिक जीवनका धेरै कठिन कामहरू सजिलै र छिटो सम्पन्न गर्न सक्छौँ।",
        "हिजो बेलुका घर फर्किने क्रममा बाटोमा धेरै ट्राफिक भएकाले म निर्धारित समयभन्दा ढिलो पुगेँ।",
        "नेपालमा कृत्रिम बुद्धिमत्ताको विकाससँगै शिक्षा, स्वास्थ्य र कृषि क्षेत्रमा नयाँ अवसरहरू सिर्जना भइरहेका छन्।",
    ],

    "romanized": [
        "Aaja bihana college jaane tayari garda maile aafno sabai aawashyak kagajaat ra kitaabh haru jholama rakhna birsiye.",
        "Hamro college ma arko hapta aayojana huna lageko karyakram ma bidhyarthi harule aafno srijanatmak pariyojana prastut garnechan.",
        "Prabidhiko sahi prayog garna sake hami le dainik jivan ka dherai kathin kaam haru sajilai ra chhito sampanna garna sakchhau.",
        "Hijo beluka ghar farkine kramma bato ma dherai traffic bhaekale ma nirdharit samaya bhanda dhilo puge.",
        "Nepal ma krutrim buddhimatta ko bikas sangai shiksha, swasthya ra krishi kshetra ma naya awasar haru srijana bhairaheka chan.",
    ],

    "english": [
        "I usually prepare my assignments in the evening because I have several practical classes and project activities during the day.",
        "Artificial intelligence is changing the way students learn, communicate, and solve problems in their everyday lives.",
        "Our team is working together to develop a project that can create awareness about the harmful effects of air pollution.",
        "Before attending the presentation, I reviewed my slides carefully to make sure that all the important information was included.",
        "Technology can make education more accessible by providing students with useful learning resources and personalized guidance.",
    ],

    "code_mixed": [
        "आज मैले आफ्नो college assignment complete गर्नका लागि केही important resources खोजेर notes तयार पारेँ।",
        "हाम्रो team ले air pollution सम्बन्धी awareness video बनाउन animation र voice-over प्रयोग गरिरहेको छ।",
        "भोलि हुने project presentation का लागि हामीले सबै slides र demonstration पहिले नै prepare गरिसकेका छौँ।",
        "यदि internet connection राम्रो भयो भने म आजै आफ्नो project को final version GitHub मा upload गर्छु।",
        "Artificial Intelligence को प्रयोग गरेर हामीले students लाई उनीहरूको career development का लागि personalized guidance दिन सक्छौँ।",
    ],
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32

def generate_model(model_name, model_path):
    print(f"\nLoading {model_name}: {model_path}")

    model = ParlerTTSForConditionalGeneration.from_pretrained(
        str(model_path),
        torch_dtype=DTYPE,
        attn_implementation="eager",
        local_files_only=True,
    ).to(DEVICE)

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True,
    )

    model.eval()

    description_inputs = tokenizer(
        DESCRIPTION,
        return_tensors="pt",
    ).to(DEVICE)

    output_dir = OUTPUT_ROOT / model_name
    output_dir.mkdir(parents=True, exist_ok=True)

    for category, sentences in SAMPLES.items():
        category_dir = output_dir / category
        category_dir.mkdir(parents=True, exist_ok=True)

        for index, sentence in enumerate(sentences, start=1):
            output_file = category_dir / f"{index:02d}.wav"

            if output_file.exists():
                print(f"Skipping existing: {output_file}")
                continue

            print(f"{model_name} | {category} | Sample {index}")

            prompt_inputs = tokenizer(
                sentence,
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

            sf.write(str(output_file), audio_array, 44100)
            print(f"Saved: {output_file}")

    del model, tokenizer, description_inputs

    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    print(f"\nFinished {model_name}")


if __name__ == "__main__":
    generate_model(
        "v1",
        ROOT / "outputs" / "swar_samrat_v1",
    )

    generate_model(
        "v2",
        ROOT / "outputs" / "swar_samrat_v2",
    )

    print("\nV1 vs V2 natural sentence comparison completed.")
