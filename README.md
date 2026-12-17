# Swar Samrat

Swar Samrat is a Nepali speech synthesis system developed to generate natural speech from Nepali, English, and mixed-language text.

The project includes two trained model versions, a Flask-based web application, and scripts for dataset preparation, model training, testing, and evaluation.

## Supported Input Categories

1. **Devanagari Nepali** – Nepali text written in Devanagari script.
2. **English** – English-language text.
3. **Nepali-English Code-mixed** – Text containing both Nepali and English.
4. **Romanized Nepali** – Nepali language written using the Latin alphabet.

## Model Versions

| Model | Primary use |
|---|---|
| Swar Samrat v1 | English speech generation |
| Swar Samrat v2 | Devanagari Nepali and Nepali-English code-mixed speech generation |
| Swar Samrat v2 (default) | Romanized Nepali speech generation |

The application detects the input category and selects the corresponding model. Romanized Nepali uses v2 by default.

## Project Structure

\`\`\`text
Swar_Samrat/
├── models/
│   ├── swar_samrat_v1/
│   └── swar_samrat_v2/
├── scripts/
├── training/
├── web_app/
│   ├── app.py
│   ├── static/
│   │   └── style.css
│   └── templates/
│       └── index.html
├── data/
├── outputs/
├── reports/
├── .gitignore
├── requirements.txt
├── requirements-cpu.txt
├── requirements-gpu.txt
├── requirements-training.txt
└── README.md
\`\`\`

## Requirements

- Python 3.12 (locally tested)
- pip
- Git
- Swar Samrat v1 and v2 model checkpoints
- NVIDIA GPU for GPU-based training

## Installation

### 1. Clone the repository

\`\`\`bash
git clone https://github.com/mamtasahu1/Swar_Samrat.git
cd Swar_Samrat
\`\`\`

### 2. Create a virtual environment

\`\`\`bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
\`\`\`

### 3. CPU installation

For CPU-based application usage:

\`\`\`bash
pip install -r requirements-cpu.txt
\`\`\`

For CPU-based training and evaluation:

\`\`\`bash
pip install -r requirements-training.txt
\`\`\`

### 4. GPU installation (CUDA 12.8)

Install the CUDA 12.8-compatible PyTorch packages:

\`\`\`bash
pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
\`\`\`

Install the remaining GPU training dependencies:

\`\`\`bash
pip install -r requirements-gpu.txt
\`\`\`

A compatible NVIDIA driver and CUDA-capable GPU are required.

## Model Checkpoint Setup

Model checkpoints are approximately 3.6 GB each and are not included in the GitHub repository.

Obtain both checkpoint directories separately and place them in the project root:

\`\`\`text
models/
├── swar_samrat_v1/
└── swar_samrat_v2/
\`\`\`

Each directory must contain its model weights, configuration, and tokenizer files.

The application checks the `outputs/` directory first and falls back to `models/` if the corresponding output checkpoint is unavailable.

Expected paths:

- `outputs/swar_samrat_v1/` or `models/swar_samrat_v1/`
- `outputs/swar_samrat_v2/` or `models/swar_samrat_v2/`

## Running the Web Application

From the project root, activate the virtual environment and execute:

\`\`\`bash
python web_app/app.py
\`\`\`

Open the application in your browser:

http://127.0.0.1:5000

The application detects the input category, selects the appropriate model, generates speech, and provides audio playback.

CUDA is selected automatically when available; otherwise, the application uses CPU.

**Note:** Flask's built-in development server is intended for development and local testing, not production deployment.

## Training and Evaluation

The `scripts/` directory contains scripts for:

- Dataset preparation and processing.
- Model training.
- Single-speaker training.
- Swar Samrat v1 and v2 training workflows.
- Speech generation and testing.
- Model comparison.
- Formal evaluation.
- Audio transcription and comparison.

The `training/` directory contains supporting modules for model arguments, dataset handling, evaluation, and training utilities.

Training requires the appropriate datasets, dependencies, and computational resources. Refer to the separate dataset documentation for dataset preparation details.

## Dependency Files

| File | Purpose |
|---|---|
| `requirements.txt` | Common application dependencies |
| `requirements-cpu.txt` | CPU PyTorch dependencies |
| `requirements-training.txt` | CPU training and evaluation dependencies |
| `requirements-gpu.txt` | GPU training and evaluation dependencies; PyTorch is installed separately |

## Data and Model Availability

Large model checkpoints, original datasets, recorded audio, generated outputs, local virtual environments, and temporary experiment files are not included in the GitHub repository.

They must be obtained or prepared separately when reproducing the project.

## Project Development

Swar Samrat includes two model versions, multilingual speech generation, a web application, and supporting workflows for training, testing, and evaluation across its supported input categories.
