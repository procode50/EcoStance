"""Hugging Face Spaces Entrypoint (Gradio Web UI + FastAPI REST API on Port 7860).

Serves:
- Interactive Gradio Interface at `/` (Single Stance Analyzer, Integrated Gradients, 1,000+ sample CSV evaluator)
- Full FastAPI REST API at `/api/v1/*` and Swagger UI at `/docs`
"""
from __future__ import annotations

import os
os.environ["GRADIO_SSR_MODE"] = "false"
# Run CompactStudentSLM cleanly on CPU (~50ms latency, zero ZeroGPU quota burn, no CUDA init errors)
os.environ["CUDA_VISIBLE_DEVICES"] = ""

try:
    import spaces
except ImportError:
    spaces = None

import csv
import io
import socket
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.main import app as fastapi_app, get_engine

VALID_LABELS = {"FAVOUR", "AGAINST", "NONE"}


if spaces is not None:
    @spaces.GPU(duration=30)
    def gpu_status_probe() -> str:
        """ZeroGPU-compatible hardware probe hook."""
        return f"CUDA available: {torch.cuda.is_available()}"
else:
    def gpu_status_probe() -> str:
        return f"CUDA available: {torch.cuda.is_available()}"


def analyze_single(text: str, explain: bool) -> Tuple[Dict[str, float], str, List[List[Any]]]:
    """Run single-text stance inference and optional Integrated Gradients."""
    if not text or not text.strip():
        return {}, "Please enter text to analyze.", []

    eng = get_engine()
    res = eng.predict(text, explain=bool(explain))
    if res.get("error") and res.get("predicted_label") is None:
        return {}, f"Error: {res['error']}", []

    probs = res.get("probabilities") or {}
    meta_lines = [
        f"Predicted Stance : {res['predicted_label']} ({res['confidence'] * 100:.2f}%)",
        f"Language         : {res.get('language')} ({res.get('script')} script)",
        f"Code-Mixed       : {res.get('is_code_mixed')}",
        f"Negation Detected: {res.get('has_negation')}",
        f"Latency          : {res.get('latency_ms')} ms (Device: {res.get('device')})",
    ]
    ig_rows = [
        [item["token"], item["attribution"]]
        for item in (res.get("explanations") or [])
    ]
    return probs, "\n".join(meta_lines), ig_rows


def process_evaluation_csv(
    file_path: Optional[str],
    text_column: str,
    group_id: str,
) -> Tuple[Optional[str], str, List[List[Any]]]:
    """Process uploaded evaluation CSV (Id, text) into output_<group_id>.csv (Id, label)."""
    if not file_path:
        return None, "Please upload a CSV file first.", []

    raw_bytes = Path(file_path).read_bytes()
    try:
        decoded = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        decoded = raw_bytes.decode("latin-1")

    reader = csv.DictReader(io.StringIO(decoded))
    if not reader.fieldnames:
        return None, "Uploaded CSV has no header row.", []

    fields_map = {f.strip(): f for f in reader.fieldnames}
    id_col = fields_map.get("Id") or fields_map.get("id") or fields_map.get("ID")
    txt_col = fields_map.get(text_column.strip()) or fields_map.get("text") or fields_map.get("Text")
    if not txt_col:
        return None, f"Column '{text_column}' not found. Available columns: {reader.fieldnames}", []

    rows = list(reader)
    if not rows:
        return None, "Uploaded CSV contains 0 data rows.", []
    if len(rows) > 5000:
        rows = rows[:5000]

    texts = [r.get(txt_col, "") or "" for r in rows]
    eng = get_engine()
    batch_out = eng.predict_batch(texts, explain=False, batch_size=32)
    results = batch_out["results"]

    clean_group = (group_id or "group_01").strip().replace(" ", "_")
    out_dir = Path(tempfile.mkdtemp(prefix="indic_eval_"))
    out_csv_path = out_dir / f"output_{clean_group}.csv"

    counts = {"FAVOUR": 0, "AGAINST": 0, "NONE": 0}
    preview_rows: List[List[Any]] = []
    out_records: List[Tuple[str, str]] = []

    for idx, (orig, res) in enumerate(zip(rows, results)):
        row_id = orig[id_col] if id_col else str(idx + 1)
        lbl = res.get("predicted_label")
        if lbl not in VALID_LABELS:
            lbl = "NONE"
        counts[lbl] += 1
        out_records.append((row_id, lbl))
        if idx < 25:
            preview_rows.append([
                row_id,
                (orig.get(txt_col, "") or "")[:80],
                lbl,
                res.get("confidence"),
                res.get("language"),
            ])

    with open(out_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Id", "label"])
        writer.writerows(out_records)

    summary = (
        f"Processed {len(out_records)} rows in {batch_out['latency_ms']} ms "
        f"({batch_out['throughput_items_per_sec']} items/sec)\n"
        f"Class Breakdown: {counts}\n"
        f"Ready to download: {out_csv_path.name}"
    )
    return str(out_csv_path), summary, preview_rows


def build_gradio_ui() -> gr.Blocks:
    with gr.Blocks(title="Indic Climate Stance Detection SLM") as demo:
        gr.Markdown(
            "# Indic Climate Stance Detection SLM\n"
            "Multilingual 3-class climate stance classification (`FAVOUR`, `AGAINST`, `NONE`) "
            "for **Hindi, Bengali, Hinglish, Banglish, and English** using a 4-layer LoRA-adapted MuRIL Student SLM.\n\n"
            "**REST API Endpoints**: `/api/v1/predict` · `/api/v1/predict/batch` · `/api/v1/predict/file` · "
            "`/api/v1/health` · `/api/v1/model/info` · [Swagger Docs](/docs)"
        )

        with gr.Tab("Single Stance Analyzer"):
            with gr.Row():
                with gr.Column(scale=2):
                    text_in = gr.Textbox(
                        label="Social Media Comment (Hindi / Bengali / Hinglish / Banglish / English)",
                        placeholder="Enter text e.g. जलवायु परिवर्तन हमारे लिए गंभीर खतरा है।",
                        lines=4,
                    )
                    explain_chk = gr.Checkbox(label="Compute Integrated Gradients Token Attribution", value=False)
                    analyze_btn = gr.Button("Analyze Stance", variant="primary")

                    gr.Examples(
                        examples=[
                            ["जलवायु परिवर्तन हमारे अस्तित्व के लिए सबसे गंभीर खतरा है।", True],
                            ["জলবায়ু পরিবর্তন একটি বাস্তব ও ভয়াবহ সংকট, এখনই পদক্ষেপ নেওয়া জরুরি।", False],
                            ["Yeh sab global warming ka drama hai, koi serious issue nahi hai bhai.", False],
                            ["Global warming kono issue na, shob fake news ar natok.", False],
                            ["Renewable energy investments are essential to fight climate change.", False],
                            ["सौर ऊर्जा पैनल लगाने का सरकारी खर्च कितना आता है?", False],
                        ],
                        inputs=[text_in, explain_chk],
                    )
                with gr.Column(scale=2):
                    probs_out = gr.Label(label="Class Probability Distribution", num_top_classes=3)
                    meta_out = gr.Textbox(label="Prediction & Linguistic Profile", lines=6, interactive=False)
                    ig_out = gr.Dataframe(
                        headers=["Token", "IG Attribution"],
                        label="Top Token Attributions (when enabled)",
                        interactive=False,
                    )

            analyze_btn.click(
                fn=analyze_single,
                inputs=[text_in, explain_chk],
                outputs=[probs_out, meta_out, ig_out],
            )

        with gr.Tab("Batch Evaluation (input.csv -> output_<group_id>.csv)"):
            gr.Markdown(
                "Upload `input.csv` containing `Id` and `text` columns (supports 1,000+ rows) "
                "to generate `output_<group_id>.csv` with exact `Id,label` alignment."
            )
            with gr.Row():
                file_in = gr.File(label="Upload CSV Dataset", file_types=[".csv"])
                with gr.Column():
                    text_col_in = gr.Textbox(label="Text Column Name", value="text")
                    group_id_in = gr.Textbox(label="Group ID", value="group_01")
                    batch_btn = gr.Button("Run Batch Classification", variant="primary")
            file_out = gr.File(label="Download output_<group_id>.csv")
            batch_summary = gr.Textbox(label="Batch Summary", lines=4, interactive=False)
            batch_preview = gr.Dataframe(
                headers=["Id", "Text (Preview)", "Predicted Label", "Confidence", "Language"],
                label="First 25 Predictions Preview",
                interactive=False,
            )

            batch_btn.click(
                fn=process_evaluation_csv,
                inputs=[file_in, text_col_in, group_id_in],
                outputs=[file_out, batch_summary, batch_preview],
            )

        with gr.Tab("Model & API Reference"):
            gr.Markdown(
                "### Architecture Summary\n"
                "- **Base Encoder**: `google/muril-base-cased` (depth-pruned from 12 to **4 layers**)\n"
                "- **Adapter**: PEFT LoRA (`r=8`, `alpha=16`) on `query` & `value` projections\n"
                "- **Pooling & Head**: Mask-aware Mean Pooling + Linear (`768 -> 3`)\n"
                "- **Parameters**: `180,953,859` total | `100,611` trainable\n"
                "- **Checkpoint**: `models/student/lora_adapter_kd.pt`\n\n"
                "### REST API Usage (`POST /api/v1/predict`)\n"
                "```bash\n"
                'curl -X POST "https://m1cr0w4v3-indic-climate-stance-slm.hf.space/api/v1/predict" \\\n'
                '  -H "Content-Type: application/json" \\\n'
                '  -d \'{"text": "जलवायु परिवर्तन बहुत गंभीर खतरा है", "explain": false}\'\n'
                "```"
            )
    return demo


# Remove FastAPI's fallback "/" route if mounted so Gradio serves "/" cleanly while /api/v1/* stays intact
fastapi_app.router.routes = [
    r for r in fastapi_app.router.routes
    if getattr(r, "path", None) != "/"
]

demo = build_gradio_ui()
app = gr.mount_gradio_app(fastapi_app, demo, path="/")

if __name__ == "__main__":
    import uvicorn
    gradio_port = os.getenv("GRADIO_SERVER_PORT")
    env_port = os.getenv("PORT")
    target_port = int(gradio_port or env_port or "7860")
    print(f"[*] HF Space Launch Env: PORT={env_port}, GRADIO_SERVER_PORT={gradio_port}, target={target_port}")
    uvicorn.run(app, host="0.0.0.0", port=target_port)
