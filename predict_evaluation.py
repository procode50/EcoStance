"""Official Evaluation Prediction Script (input.csv -> output_<group_id>.csv).

Generates final stance predictions for the professor's evaluation dataset
preserving exact Id ordering and strict schema compliance:
- Input:  input.csv with columns [Id, text]
- Output: output_<group_id>.csv with columns [Id, label]

Supports:
1. Direct local model inference (default, fast batched execution)
2. Remote Hugging Face Spaces REST API inference (--api-url)

Usage:
    python predict_evaluation.py --input input.csv --group-id G01
    python predict_evaluation.py --input input.csv --group-id G01 --api-url https://user-space.hf.space
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

VALID_LABELS = {"FAVOUR", "AGAINST", "NONE"}


def read_input_csv(input_path: Path, id_col: str = "Id", text_col: str = "text") -> List[Tuple[str, str]]:
    """Read input.csv preserving exact IDs, order, and UTF-8 / BOM handling."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    raw_bytes = input_path.read_bytes()
    try:
        decoded = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        decoded = raw_bytes.decode("latin-1")

    reader = csv.DictReader(decoded.splitlines())
    if not reader.fieldnames:
        raise ValueError("Input CSV has no header row.")

    # Handle case-insensitive Id / text fallback if exact column names differ slightly
    fields_map = {f.strip(): f for f in reader.fieldnames}
    actual_id_col = fields_map.get(id_col) or fields_map.get("id") or fields_map.get("ID")
    actual_text_col = fields_map.get(text_col) or fields_map.get("Text") or fields_map.get("comment")

    if not actual_id_col or not actual_text_col:
        raise ValueError(
            f"Input CSV must contain '{id_col}' and '{text_col}' columns. "
            f"Found columns: {reader.fieldnames}"
        )

    rows: List[Tuple[str, str]] = []
    for row in reader:
        row_id = row[actual_id_col]
        row_text = row[actual_text_col] if row[actual_text_col] is not None else ""
        rows.append((row_id, row_text))

    return rows


def predict_local(texts: List[str], batch_size: int = 32) -> List[Dict[str, Any]]:
    """Run fast batched inference using the local CompactStudentSLM checkpoint."""
    from backend.model_loader import get_inference_engine

    engine = get_inference_engine()
    out = engine.predict_batch(texts, explain=False, batch_size=batch_size)
    return out["results"]


def predict_remote_api(texts: List[str], api_url: str, chunk_size: int = 100) -> List[Dict[str, Any]]:
    """Run predictions via the deployed Hugging Face Spaces /api/v1/predict/batch endpoint."""
    endpoint = api_url.rstrip("/") + "/api/v1/predict/batch"
    all_results: List[Dict[str, Any]] = []

    for start in range(0, len(texts), chunk_size):
        chunk = texts[start:start + chunk_size]
        payload = json.dumps({"texts": chunk, "explain": False}).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=payload,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            all_results.extend(body["results"])
        print(f"    Processed {min(start + chunk_size, len(texts))}/{len(texts)} samples via API...")

    return all_results


def write_and_verify_output(
    output_path: Path,
    input_rows: List[Tuple[str, str]],
    predictions: List[Dict[str, Any]],
) -> None:
    """Write output_<group_id>.csv and strictly verify ID parity, order, and valid labels."""
    assert len(input_rows) == len(predictions), (
        f"Row count mismatch: {len(input_rows)} input vs {len(predictions)} predictions"
    )

    label_counts = {"FAVOUR": 0, "AGAINST": 0, "NONE": 0}
    lang_counts: Dict[str, int] = {}
    fallback_count = 0

    output_rows: List[Tuple[str, str]] = []
    for (row_id, _), pred in zip(input_rows, predictions):
        lbl = pred.get("predicted_label")
        if lbl not in VALID_LABELS:
            # Safe fallback to NONE if input row text was completely empty/non-linguistic
            lbl = "NONE"
            fallback_count += 1
        label_counts[lbl] += 1
        lng = pred.get("language") or "Unknown"
        lang_counts[lng] = lang_counts.get(lng, 0) + 1
        output_rows.append((row_id, lbl))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Id", "label"])
        writer.writerows(output_rows)

    # Strict Read-Back Verification
    with open(output_path, "r", encoding="utf-8") as f:
        verify_reader = csv.DictReader(f)
        assert verify_reader.fieldnames == ["Id", "label"], f"Invalid headers: {verify_reader.fieldnames}"
        written = list(verify_reader)

    assert len(written) == len(input_rows), "Written row count mismatch!"
    for (in_id, _), out_row in zip(input_rows, written):
        assert out_row["Id"] == str(in_id), f"ID mismatch: {out_row['Id']} != {in_id}"
        assert out_row["label"] in VALID_LABELS, f"Invalid label written: {out_row['label']}"

    print("\n" + "=" * 65)
    print(f"  EVALUATION PREDICTION COMPLETE: {output_path.name}")
    print("=" * 65)
    print(f"  • Total Samples      : {len(written)}")
    print(f"  • Exact ID Alignment : VERIFIED (100% match & order preserved)")
    print(f"  • Fallback Labels    : {fallback_count}")
    print(f"  • Label Distribution : {label_counts}")
    print(f"  • Detected Languages : {lang_counts}")
    print(f"  • Output File        : {output_path.resolve()}")
    print("=" * 65)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate output_<group_id>.csv predictions from evaluation input.csv"
    )
    parser.add_argument("--input", required=True, help="Path to evaluation input.csv (columns: Id, text)")
    parser.add_argument("--group-id", required=True, help="Team/Group ID (used for output_<group_id>.csv)")
    parser.add_argument("--output", default=None, help="Optional explicit output file path")
    parser.add_argument(
        "--api-url",
        default=None,
        help="Optional deployed Hugging Face Space base URL (runs local model if omitted)",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for local inference")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output) if args.output else input_path.parent / f"output_{args.group_id}.csv"

    print(f"[*] Reading evaluation file: {input_path}")
    input_rows = read_input_csv(input_path)
    texts = [t for _, t in input_rows]
    print(f"[+] Loaded {len(input_rows)} samples.")

    t0 = time.perf_counter()
    if args.api_url:
        print(f"[*] Submitting predictions to remote API: {args.api_url}")
        predictions = predict_remote_api(texts, api_url=args.api_url)
    else:
        print(f"[*] Running local batched inference (batch_size={args.batch_size})...")
        predictions = predict_local(texts, batch_size=args.batch_size)
    elapsed = time.perf_counter() - t0
    print(f"[+] Inference finished in {elapsed:.2f}s ({len(texts)/max(elapsed, 1e-6):.1f} samples/sec)")

    write_and_verify_output(output_path, input_rows, predictions)


if __name__ == "__main__":
    main()
