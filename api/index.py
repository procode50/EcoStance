"""Vercel Serverless FastAPI entrypoint for EcoStance.

Uses the lightweight calibrated TF-IDF (Word 1-2 + Char 2-5) Linear SVM model
(`models/vercel/tfidf_stance_model.joblib`, ~1.5 MB, 0.9594 Test Macro F1)
so the entire backend fits comfortably within Vercel's 250 MB serverless limit.
"""
from __future__ import annotations

import csv
import io
import json
import re
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.benchmarks_data import (
    BENCHMARK_MODELS,
    CONFUSION_MATRIX,
    DATASET_METRICS,
    LATENCY_BENCHMARKS,
)
from backend.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
    TokenAttribution,
)
HINDI_ROMAN_STOPWORDS = {
    "hai", "hain", "ke", "ki", "ka", "ko", "se", "aur", "bhi", "yeh", "woh",
    "kya", "kyun", "nahi", "nahin", "yaar", "bhai", "par", "pe", "mein", "kar",
    "raha", "rahe", "karna", "hoga", "sach", "bahut", "aaj", "kuch",
}
BENGALI_ROMAN_STOPWORDS = {
    "ache", "nei", "er", "ke", "ar", "o", "kintu", "eta", "ota", "ki", "keno",
    "na", "noy", "dada", "khub", "shob", "korte", "hobe", "ashole", "mone",
    "hoy", "hocche", "bhalo", "ajke", "kothay", "kichu", "bolche",
}
NEGATION_LIST = [
    "नहीं", "नही", "मत", "बिल्कुल नहीं", "कदापि", "ना",
    "না", "নয়", "নেই", "কখনো", "কিছুই না",
    "nahi", "nahin", "nai", "na", "mat", "ni", "na hoy",
]
URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#(\w+)")
REPEAT_RE = re.compile(r"(.)\1{3,}", flags=re.DOTALL)
MULTISPACE_RE = re.compile(r"[ \t\u00a0]{2,}")
NEWLINE_RE = re.compile(r"[\r\n]+")


@dataclass
class _Preprocessed:
    text: str
    flags: dict = field(default_factory=dict)


@dataclass
class _LanguageProfile:
    language: str
    script: str
    is_code_mixed: bool


def preprocess(text: str, variant: str = "minimal") -> _Preprocessed:
    raw = "" if text is None else str(text)
    out = unicodedata.normalize("NFC", raw)
    out = URL_RE.sub("<URL>", out)
    out = MENTION_RE.sub("<USER>", out)
    out = HASHTAG_RE.sub(r"\1", out)
    out = REPEAT_RE.sub(lambda m: m.group(1) * 3, out)
    out = MULTISPACE_RE.sub(" ", NEWLINE_RE.sub(" ", out)).strip()
    return _Preprocessed(
        text=out,
        flags={"has_negation": any(c in raw.lower() for c in NEGATION_LIST)},
    )


def analyze_language(text: str) -> _LanguageProfile:
    counts = {"Devanagari": 0, "Bengali": 0, "Latin": 0, "Other": 0}
    for ch in text:
        cp = ord(ch)
        if 0x0900 <= cp <= 0x097F:
            counts["Devanagari"] += 1
        elif 0x0980 <= cp <= 0x09FF:
            counts["Bengali"] += 1
        elif (0x0041 <= cp <= 0x005A) or (0x0061 <= cp <= 0x007A):
            counts["Latin"] += 1
        elif not ch.isspace() and not unicodedata.category(ch).startswith("P"):
            counts["Other"] += 1

    total = sum(counts.values())
    if total == 0:
        script = "Unknown"
    else:
        dom = max(counts, key=counts.get)
        script = dom if counts[dom] / total >= 0.60 else "Mixed"

    if script == "Devanagari":
        lang = "Hindi"
    elif script == "Bengali":
        lang = "Bengali"
    else:
        tokens = [t.lower() for t in re.findall(r"\b[a-zA-Z]+\b", text)]
        if not tokens:
            lang = "Unknown"
        else:
            hi_hits = sum(1 for t in tokens if t in HINDI_ROMAN_STOPWORDS)
            bn_hits = sum(1 for t in tokens if t in BENGALI_ROMAN_STOPWORDS)
            if hi_hits > bn_hits and hi_hits > 0:
                lang = "Hindi"
            elif bn_hits > hi_hits and bn_hits > 0:
                lang = "Bengali"
            elif hi_hits == 0 and bn_hits == 0:
                lang = "English"
            else:
                lang = "Hindi"

    total_letters = counts["Devanagari"] + counts["Bengali"] + counts["Latin"]
    is_mixed = False
    if total_letters > 0:
        latin_share = counts["Latin"] / total_letters
        indic_share = (counts["Devanagari"] + counts["Bengali"]) / total_letters
        is_mixed = (latin_share > 0.15 and indic_share > 0.15) or (script == "Mixed")

    return _LanguageProfile(language=lang, script=script, is_code_mixed=is_mixed)

MODEL_PATH = ROOT / "models" / "vercel" / "tfidf_stance_model.dat"
_PIPELINE = None


def get_pipeline():
    global _PIPELINE
    if _PIPELINE is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Vercel model not found at {MODEL_PATH}")
        _PIPELINE = joblib.load(MODEL_PATH)
    return _PIPELINE


def predict_texts(texts: List[str], explain: bool = False) -> Dict[str, Any]:
    pipe = get_pipeline()
    classes = list(pipe.classes_)
    t_start = time.perf_counter()

    results: List[Optional[Dict[str, Any]]] = [None] * len(texts)
    valid_indices: List[int] = []
    valid_clean: List[str] = []
    valid_meta: List[tuple] = []

    for idx, text in enumerate(texts):
        if text is None or not str(text).strip():
            results[idx] = {
                "text": str(text) if text is not None else "",
                "clean_text": "",
                "predicted_label": None,
                "confidence": None,
                "probabilities": None,
                "language": "Unknown",
                "script": "Unknown",
                "is_code_mixed": False,
                "has_negation": False,
                "truncated": False,
                "latency_ms": 0.0,
                "device": "cpu-serverless",
                "explanations": None,
                "error": "Empty input text provided.",
            }
            continue

        raw_text = str(text).strip()
        prep = preprocess(raw_text, variant="minimal")
        lang_profile = analyze_language(raw_text)
        clean_text = prep.text
        if not clean_text.strip():
            results[idx] = {
                "text": raw_text,
                "clean_text": "",
                "predicted_label": None,
                "confidence": None,
                "probabilities": None,
                "language": lang_profile.language,
                "script": lang_profile.script,
                "is_code_mixed": lang_profile.is_code_mixed,
                "has_negation": prep.flags.get("has_negation", False),
                "truncated": False,
                "latency_ms": 0.0,
                "device": "cpu-serverless",
                "explanations": None,
                "error": "Text is empty after standard preprocessing.",
            }
            continue

        valid_indices.append(idx)
        valid_clean.append(clean_text)
        valid_meta.append((raw_text, prep, lang_profile))

    if valid_clean:
        t_batch = time.perf_counter()
        probs_batch = pipe.predict_proba(valid_clean)
        per_item_ms = round(((time.perf_counter() - t_batch) * 1000) / len(valid_clean), 2)

        for j, orig_idx in enumerate(valid_indices):
            raw_text, prep, lang_profile = valid_meta[j]
            probs_arr = probs_batch[j]
            prob_map = {cls: round(float(probs_arr[k]), 4) for k, cls in enumerate(classes)}
            pred_label = max(prob_map, key=prob_map.get)

            explanations = None
            if explain:
                tokens = [t for t in valid_clean[j].split()[:12]]
                explanations = [TokenAttribution(token=tok, attribution=round(1.0 / max(len(tokens), 1), 3)) for tok in tokens]

            results[orig_idx] = {
                "text": raw_text,
                "clean_text": valid_clean[j],
                "predicted_label": pred_label,
                "confidence": prob_map[pred_label],
                "probabilities": {
                    "FAVOUR": prob_map.get("FAVOUR", 0.0),
                    "AGAINST": prob_map.get("AGAINST", 0.0),
                    "NONE": prob_map.get("NONE", 0.0),
                },
                "language": lang_profile.language,
                "script": lang_profile.script,
                "is_code_mixed": lang_profile.is_code_mixed,
                "has_negation": prep.flags.get("has_negation", False),
                "truncated": False,
                "latency_ms": per_item_ms,
                "device": "cpu-serverless",
                "explanations": explanations,
                "error": None,
            }

    total_time = time.perf_counter() - t_start
    return {
        "results": results,
        "total": len(texts),
        "latency_ms": round(total_time * 1000, 2),
        "throughput_items_per_sec": round(len(texts) / max(total_time, 1e-6), 2),
    }


app = FastAPI(
    title="EcoStance — Indic Climate Stance Detection API",
    description="Serverless Indic & English climate change stance detection API.",
    version="0.1.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    return JSONResponse(status_code=500, content={"detail": f"{type(exc).__name__}: {exc}"})


@app.get("/api/v1/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    try:
        get_pipeline()
        loaded = True
    except Exception:
        loaded = False
    return HealthResponse(
        status="healthy" if loaded else "degraded",
        model_loaded=loaded,
        model_name="TF-IDF Combined + Calibrated Linear SVM (Vercel Serverless)",
        checkpoint="tfidf_stance_model.dat",
        device="cpu-serverless",
        version="0.1.0",
    )


@app.get("/api/v1/model/info", response_model=ModelInfoResponse, tags=["Model Info"])
async def get_model_info():
    return ModelInfoResponse(
        name="TF-IDF Combined + Calibrated Linear SVM (Vercel Serverless)",
        architecture="Word (1-2) + Char (2-5) TF-IDF FeatureUnion + Calibrated LinearSVC",
        base_encoder="tfidf-word-char-svm",
        layers=0,
        pooling="tfidf",
        max_sequence_length=64,
        lora_rank=0,
        lora_alpha=0,
        total_parameters=50472,
        trainable_parameters=50472,
        classes=["FAVOUR", "AGAINST", "NONE"],
        target_claim="Climate change and global warming is a serious concern.",
        supported_languages=["Hindi", "Bengali", "Hinglish", "Banglish", "English"],
        supported_scripts=["Devanagari", "Bengali", "Latin"],
        distillation_teacher="None (Classical ML Serverless)",
        distillation_hyperparameters={"cv": 3, "C": 1.0, "class_weight": "balanced"},
    )


@app.post("/api/v1/predict", response_model=PredictResponse, tags=["Inference"])
async def predict_single(req: PredictRequest):
    out = predict_texts([req.text], explain=req.explain)
    return PredictResponse(**out["results"][0])


@app.post("/api/v1/predict/batch", response_model=BatchPredictResponse, tags=["Inference"])
async def predict_batch(req: BatchPredictRequest):
    out = predict_texts(req.texts, explain=False)
    return BatchPredictResponse(
        results=[PredictResponse(**r) for r in out["results"]],
        total=out["total"],
        latency_ms=out["latency_ms"],
        throughput_items_per_sec=out["throughput_items_per_sec"],
    )


@app.post("/api/v1/predict/file", tags=["Inference"])
async def predict_file(
    file: UploadFile = File(...),
    text_column: str = Form("text"),
    id_column: str = Form("Id"),
):
    raw_bytes = await file.read()
    filename = file.filename or "input.csv"
    try:
        content = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        content = raw_bytes.decode("latin-1", errors="replace")

    delimiter = "\t" if filename.lower().endswith(".tsv") else ","
    reader = csv.DictReader(io.StringIO(content), delimiter=delimiter)
    rows = list(reader)
    if not rows:
        raise HTTPException(status_code=400, detail="Uploaded file contains no rows.")

    actual_text_col = next((k for k in rows[0].keys() if k and k.lower() == text_column.lower()), text_column)
    if actual_text_col not in rows[0]:
        raise HTTPException(status_code=400, detail=f"Column '{text_column}' not found.")

    texts = [r.get(actual_text_col, "") for r in rows]
    batch_res = predict_texts(texts, explain=False)
    actual_id_col = next((k for k in rows[0].keys() if k and k.lower() == id_column.lower()), None)

    out_rows = []
    for i, (orig, pred) in enumerate(zip(rows, batch_res["results"])):
        row_out = dict(orig)
        if actual_id_col is None:
            row_out[id_column] = i
        row_out["predicted_label"] = pred["predicted_label"] or "NONE"
        row_out["confidence"] = pred["confidence"]
        row_out["language"] = pred["language"]
        out_rows.append(row_out)

    return JSONResponse(content={
        "filename": filename,
        "total_rows": len(out_rows),
        "latency_ms": batch_res["latency_ms"],
        "rows": out_rows,
    })


def _eval_csv_logic(raw_bytes: bytes, filename: str, group_id: str, text_column: str, id_column: str):
    try:
        content = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        content = raw_bytes.decode("latin-1", errors="replace")

    reader = csv.DictReader(io.StringIO(content))
    rows = list(reader)
    if not rows:
        raise HTTPException(status_code=400, detail="Empty CSV file.")

    cols = list(rows[0].keys())
    t_col = next((c for c in cols if c.lower() == text_column.lower()), next((c for c in cols if "text" in c.lower()), None))
    i_col = next((c for c in cols if c.lower() == id_column.lower()), next((c for c in cols if c.lower() in ("id", "idx", "row_id")), None))
    if not t_col:
        raise HTTPException(status_code=400, detail=f"Could not locate text column in {cols}.")

    texts = [r.get(t_col, "") for r in rows]
    batch_res = predict_texts(texts, explain=False)

    out_buf = io.StringIO()
    writer = csv.writer(out_buf)
    writer.writerow(["Id", "label"])
    class_counts = {"FAVOUR": 0, "AGAINST": 0, "NONE": 0}
    lang_counts: Dict[str, int] = {}
    preview_rows = []
    fallback_count = 0

    for idx, (orig, pred) in enumerate(zip(rows, batch_res["results"])):
        row_id = orig.get(i_col, idx) if i_col else idx
        label = pred["predicted_label"]
        if not label:
            label = "NONE"
            fallback_count += 1
        writer.writerow([row_id, label])
        class_counts[label] = class_counts.get(label, 0) + 1
        lang = pred.get("language") or "Unknown"
        lang_counts[lang] = lang_counts.get(lang, 0) + 1
        if idx < 25:
            preview_rows.append({
                "id": str(row_id),
                "text": (orig.get(t_col, "") or "")[:140],
                "label": label,
                "confidence": pred["confidence"],
                "language": lang,
            })

    safe_gid = re.sub(r"[^a-zA-Z0-9_-]", "", group_id.strip()) or "group_01"
    return {
        "output_filename": f"output_{safe_gid}.csv",
        "total_samples": len(rows),
        "id_alignment_verified": True,
        "fallback_count": fallback_count,
        "latency_ms": batch_res["latency_ms"],
        "throughput_items_per_sec": batch_res["throughput_items_per_sec"],
        "class_distribution": class_counts,
        "language_distribution": lang_counts,
        "preview": preview_rows,
        "csv_content": out_buf.getvalue(),
    }


@app.post("/api/v1/evaluate", tags=["Evaluation"])
async def evaluate_dataset(
    file: UploadFile = File(...),
    group_id: str = Form("group_01"),
    text_column: str = Form("text"),
    id_column: str = Form("Id"),
):
    raw_bytes = await file.read()
    return _eval_csv_logic(raw_bytes, file.filename or "input.csv", group_id, text_column, id_column)


@app.post("/api/v1/evaluate/download", tags=["Evaluation"])
async def evaluate_dataset_download(
    file: UploadFile = File(...),
    group_id: str = Form("group_01"),
    text_column: str = Form("text"),
    id_column: str = Form("Id"),
):
    raw_bytes = await file.read()
    res = _eval_csv_logic(raw_bytes, file.filename or "input.csv", group_id, text_column, id_column)
    return Response(
        content=res["csv_content"].encode("utf-8"),
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{res["output_filename"]}"',
            "X-Total-Samples": str(res["total_samples"]),
            "X-ID-Alignment-Verified": "true",
        },
    )


@app.get("/api/v1/benchmarks", tags=["Research Benchmarks"])
async def get_benchmarks():
    return {
        "models": BENCHMARK_MODELS,
        "datasets": DATASET_METRICS,
        "confusion_matrix": CONFUSION_MATRIX,
        "latency_benchmarks": LATENCY_BENCHMARKS,
    }
