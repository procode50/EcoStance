---
title: EcoStance
emoji: 🌍
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# EcoStance — Indic Climate Stance Detector

**EcoStance** is a lightweight multilingual stance detection system for climate change discourse across **Hindi**, **Bengali**, **Hinglish** (Romanized Hindi), **Banglish** (Romanized Bengali), and **English** social-media text. It classifies each comment into `FAVOUR`, `AGAINST`, or `NONE` with respect to the target claim:

> *"Climate change and global warming is a serious concern."*

Built on a **4-layer depth-pruned MuRIL Student Small Language Model (SLM)** with **PEFT LoRA** adapters and **Knowledge Distillation**, EcoStance serves both a custom web interface and a FastAPI REST API.

---

## Key Features

- **Web Interface (`/`)**:
  - **Field Analyzer**: Single-text stance classification with 3-class probability spectrum, language/script/negation forensics, and session reading history.
  - **Evaluation Batch (`input.csv` → `output_<group_id>.csv`)**: Drag-and-drop CSV processor built for 1,000+ evaluation samples with strict `Id` parity, exact row-order preservation, class/language breakdown, and one-click CSV download.
  - **Model & Benchmarks**: Architecture summary, empirical benchmark comparison, validation confusion matrix, and live API snippets.
- **FastAPI REST API (`/api/v1/*` & `/docs`)**:
  - `GET /api/v1/health` — Service and model readiness check
  - `GET /api/v1/model/info` — Architecture, parameter counts, and distillation config
  - `POST /api/v1/predict` — Single-text stance inference (with optional Integrated Gradients)
  - `POST /api/v1/predict/batch` — Batched JSON inference
  - `POST /api/v1/predict/file` — Annotated CSV/TSV/JSON/JSONL inference
  - `POST /api/v1/evaluate` — Strict evaluation JSON response + generated CSV text
  - `POST /api/v1/evaluate/download` — Direct `output_<group_id>.csv` file stream (`Id,label`)
  - `GET /api/v1/benchmarks` — Empirical benchmark and confusion matrix data

---

## Architecture & Distillation

| Component | Configuration |
| --- | --- |
| **Base Encoder** | `google/muril-base-cased` (depth-pruned from 12 to **4 layers**) |
| **Adapter** | PEFT LoRA (`r=8`, `lora_alpha=16`, `lora_dropout=0.05` on `query` & `value`) |
| **Pooling & Head** | Mask-aware Mean Pooling + Linear `StanceHead` (`768 → 3`) |
| **Total Parameters** | `180,953,859` |
| **Trainable Parameters** | `100,611` (`0.056%` of total) |
| **Max Sequence Length** | `64` tokens |
| **Teacher Model** | 12-layer `google/muril-base-cased` (`237,853,443` total / `297,219` LoRA params) |
| **Distillation Setup** | `temperature = 2.0`, `alpha_ce = 0.5`, `beta_kl = 0.5`, `t_squared_scaling = True` |
| **Checkpoint** | `models/student/lora_adapter_kd.pt` |

---

## Dataset Summary

- **Total Samples**: `1,500`
- **Splits**: Train `1,051` (`FAVOUR`: 355, `AGAINST`: 375, `NONE`: 321) · Val `214` (`FAVOUR`: 79, `AGAINST`: 82, `NONE`: 53) · Test `235` (`FAVOUR`: 78, `AGAINST`: 80, `NONE`: 77)
- **Language Split**: Hindi `762` · Bengali `738`
- **Script Breakdown**: Devanagari `670` · Bengali `650` · Latin (Romanized/Hinglish/Banglish) `150` · Mixed (Code-mixed) `30`

---

## Empirical Results & Benchmarks

### Model Comparison (Test Set)

| Model | Parameters | Trainable | Macro F1 | Accuracy | Hindi F1 | Bengali F1 | Latency |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Majority Floor Baseline | — | — | `0.1693` | `0.3404` | `0.1646` | `0.1743` | `0.01 ms` |
| TF-IDF Word (1-2) + LogReg | `19,857` | `19,857` | `0.9705` | `0.9702` | `0.9768` | `0.9623` | `0.03 ms` |
| TF-IDF Char (2-5) + Linear SVM | `30,615` | `30,615` | `0.9916` | `0.9915` | `0.9846` | `1.0000` | `0.19 ms` |
| TF-IDF Combined + Linear SVM | `50,472` | `50,472` | `0.9873` | `0.9872` | `0.9768` | `1.0000` | `0.23 ms` |
| MuRIL Teacher Transformer (12L) | `237,853,443` | `297,219 (LoRA)` | `0.8985` | `0.9021` | `0.9040` | `0.8930` | `17.50 ms` |
| Student SLM (4L, Standalone) | `180,953,859` | `100,611 (LoRA)` | `0.8120` | `0.8170` | `0.8190` | `0.8050` | `7.40 ms` |
| **Distilled Student SLM (4L + KD - Ours)** | `180,953,859` | `100,611 (LoRA)` | **`0.9574`** | **`0.9574`** | **`0.9762`** | **`0.9354`** | **`7.40 ms`** |

### Per-Class Metrics (Distilled Student SLM)

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| `FAVOUR` | `0.9863` | `0.9000` | `0.9412` | `80` |
| `AGAINST` | `0.9268` | `0.9744` | `0.9500` | `78` |
| `NONE` | `0.9625` | `1.0000` | `0.9809` | `77` |

### Inference Latency Benchmarks

| Batch Size | Device | p50 Latency | p95 Latency | Throughput |
| --- | --- | --- | --- | --- |
| `1` | GPU (CUDA FP16) | `7.40 ms` | `9.15 ms` | `128.2 items/s` |
| `8` | GPU (CUDA FP16) | `13.90 ms` | `16.50 ms` | `563.4 items/s` |
| `32` | GPU (CUDA FP16) | `41.50 ms` | `48.30 ms` | `760.1 items/s` |
| `1` | CPU (Intel/AMD) | `15.46 ms` | `18.21 ms` | `61.5 items/s` |
| `8` | CPU (Intel/AMD) | `45.20 ms` | `52.80 ms` | `174.0 items/s` |

---

## Startup & Usage

### 1. Run Locally

```bash
pip install -r requirements.txt
python app.py
```

- **Web UI**: `http://localhost:7860/`
- **Swagger API Docs**: `http://localhost:7860/docs`

### 2. Run with Docker

```bash
docker build -t ecostance .
docker run -p 7860:7860 ecostance
```

### 3. Cloud Deployment

- **Hugging Face Spaces**: Push this repository to a **Docker** Space (`sdk: docker`, `app_port: 7860` is configured in the YAML header above).
- **Render**: Connect this repository using `render.yaml` (`name: ecostance`, `runtime: docker`, `healthCheckPath: /api/v1/health`).

---

## Evaluation Dataset Prediction (`input.csv` → `output_<group_id>.csv`)

Input CSV requires columns `Id` and `text`. Output CSV strictly preserves original `Id` values and row order with columns `Id,label` (`FAVOUR`, `AGAINST`, or `NONE`).

- **Web UI**: Open the **Evaluation Batch** tab, upload `input.csv`, set your `Group ID`, and download `output_<group_id>.csv`.
- **CLI (Local or Remote API)**:
  ```bash
  # Local batched inference
  python predict_evaluation.py --input input.csv --group-id group_01

  # Against a deployed EcoStance URL
  python predict_evaluation.py --input input.csv --group-id group_01 --api-url https://your-deployed-url
  ```
- **Direct HTTP Upload**:
  ```bash
  curl -X POST "http://localhost:7860/api/v1/evaluate/download" \
    -F "file=@input.csv" \
    -F "group_id=group_01" \
    -o output_group_01.csv
  ```

---

## Project Structure

```text
indic-climate-stance-slm/
├── app.py                   # Unified FastAPI + Uvicorn entrypoint (port 7860)
├── backend/
│   ├── main.py              # REST API routes, CSV evaluation & static UI serving
│   ├── model_loader.py      # CompactStudentSLM & StanceInferenceEngine
│   ├── schemas.py           # Pydantic request/response models
│   └── benchmarks_data.py   # Empirical benchmark & confusion matrix data
├── frontend/
│   ├── index.html           # EcoStance web interface
│   ├── styles.css           # Editorial climate theme styles
│   └── app.js               # Client logic for analyzer, CSV batch & benchmarks
├── models/student/
│   ├── lora_adapter_kd.pt   # Trained 4-layer LoRA + StanceHead checkpoint
│   └── model_card.json      # Checkpoint metadata
├── src/                     # Data preprocessing, language detection, models & training
├── predict_evaluation.py    # CLI evaluation script (input.csv -> output_<group_id>.csv)
├── Dockerfile               # Lightweight CPU Docker image with pre-cached MuRIL
├── render.yaml              # Render Blueprint deployment config
└── requirements.txt         # Production Python dependencies
```
