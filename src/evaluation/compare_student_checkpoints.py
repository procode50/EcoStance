"""Read-only evaluation comparing the KD and No-KD student checkpoints.

Evaluates `models/student/lora_adapter_kd.pt` and `models/student/lora_adapter_nokd.pt`
on the exact same held-out test split (`data/splits/indic_climate_splits.json`),
with identical preprocessing (`variant="minimal"`), tokenizer (`google/muril-base-cased`,
`max_length=64`), architecture (`CompactStudentSLM`, 4 layers, LoRA r=8, mean pooling),
and metrics (`src/evaluation/metrics.py`).

Does not train, modify checkpoints, overwrite files, or touch production singletons.

Usage:
    python -m src.evaluation.compare_student_checkpoints
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.model_loader import CompactStudentSLM, LABELS  # noqa: E402
from src.data.preprocessing import preprocess  # noqa: E402
from src.evaluation.metrics import compute_metrics  # noqa: E402


DEFAULT_SPLITS_PATH = ROOT / "data" / "splits" / "indic_climate_splits.json"
DEFAULT_KD_CKPT = ROOT / "models" / "student" / "lora_adapter_kd.pt"
DEFAULT_NOKD_CKPT = ROOT / "models" / "student" / "lora_adapter_nokd.pt"
ENCODER_NAME = "google/muril-base-cased"


def load_test_split(splits_path: Path) -> List[Dict[str, Any]]:
    """Load the held-out test split in read-only mode."""
    if not splits_path.exists():
        raise FileNotFoundError(f"Splits file not found: {splits_path}")
    data = json.loads(splits_path.read_text(encoding="utf-8"))
    test_rows = data.get("splits", {}).get("test")
    if not test_rows:
        raise ValueError(f"No 'splits.test' rows found in {splits_path}")
    return test_rows


def load_tokenizer(encoder_name: str = ENCODER_NAME) -> AutoTokenizer:
    """Load tokenizer from local HF cache first, falling back to Hub if needed."""
    try:
        return AutoTokenizer.from_pretrained(encoder_name, local_files_only=True)
    except OSError:
        return AutoTokenizer.from_pretrained(encoder_name, local_files_only=False)


def load_student_checkpoint(
    checkpoint_path: Path,
    device: str,
    encoder_name: str = ENCODER_NAME,
    keep_layers: int = 4,
    lora_r: int = 8,
) -> Tuple[CompactStudentSLM, Dict[str, Any]]:
    """Instantiate an independent CompactStudentSLM and strictly validate adapter loading."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = CompactStudentSLM(
        encoder_name=encoder_name,
        keep_layers=keep_layers,
        r=lora_r,
    )

    raw_ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = raw_ckpt["state_dict"] if isinstance(raw_ckpt, dict) and "state_dict" in raw_ckpt else raw_ckpt
    if not isinstance(state_dict, dict) or not state_dict:
        raise RuntimeError(f"Invalid or empty state_dict in {checkpoint_path}")

    model_sd = model.state_dict()
    trainable_keys = {name for name, param in model.named_parameters() if param.requires_grad}
    frozen_keys = set(model_sd.keys()) - trainable_keys
    ckpt_keys = set(state_dict.keys())

    # Validate shapes for every tensor present in the checkpoint
    shape_mismatches = [
        f"{k}: ckpt={tuple(state_dict[k].shape)} vs model={tuple(model_sd[k].shape)}"
        for k in sorted(ckpt_keys & set(model_sd.keys()))
        if tuple(state_dict[k].shape) != tuple(model_sd[k].shape)
    ]

    # Adapter checkpoints contain only LoRA + StanceHead trainable weights;
    # frozen base encoder weights are loaded from google/muril-base-cased.
    load_res = model.load_state_dict(state_dict, strict=False)
    missing_set = set(load_res.missing_keys)
    missing_trainable = sorted(missing_set & trainable_keys)
    missing_frozen_base = sorted(missing_set & frozen_keys)
    unexpected_keys = sorted(load_res.unexpected_keys)
    extra_non_trainable_in_ckpt = sorted(ckpt_keys - trainable_keys)

    if unexpected_keys or missing_trainable or shape_mismatches:
        raise RuntimeError(
            f"Strict checkpoint validation failed for {checkpoint_path}: "
            f"unexpected_keys={unexpected_keys}, "
            f"missing_trainable_keys={missing_trainable}, "
            f"shape_mismatches={shape_mismatches}"
        )

    model.to(device)
    model.eval()
    total_params, trainable_params = model.count_parameters()

    report = {
        "checkpoint": str(checkpoint_path),
        "model_instance_id": hex(id(model)),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "checkpoint_tensors": len(state_dict),
        "expected_trainable_tensors": len(trainable_keys),
        "matched_trainable_tensors": len(ckpt_keys & trainable_keys),
        "extra_non_trainable_tensors": extra_non_trainable_in_ckpt,
        "missing_trainable_keys": missing_trainable,
        "missing_frozen_base_keys_count": len(missing_frozen_base),
        "unexpected_keys": unexpected_keys,
        "shape_mismatches": shape_mismatches,
        "strict_adapter_match": True,
    }
    return model, report


@torch.no_grad()
def evaluate_checkpoint(
    model: CompactStudentSLM,
    clean_texts: List[str],
    gold_labels: List[str],
    tokenizer: AutoTokenizer,
    device: str,
    batch_size: int = 64,
    max_length: int = 64,
) -> Tuple[Dict[str, Any], List[str]]:
    """Run deterministic eval-mode inference and compute task metrics."""
    model.eval()
    preds: List[str] = []

    for start in range(0, len(clean_texts), batch_size):
        batch_texts = clean_texts[start : start + batch_size]
        enc = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        logits = model(
            input_ids=enc["input_ids"].to(device),
            attention_mask=enc["attention_mask"].to(device),
        )
        pred_ids = logits.argmax(dim=-1).cpu().tolist()
        preds.extend(LABELS[idx] for idx in pred_ids)

    metrics = compute_metrics(gold_labels, preds, labels=LABELS)
    return metrics, preds


def format_confusion_matrix(cm: List[List[int]], labels: List[str]) -> str:
    """Render a labelled 3x3 confusion matrix."""
    header = "              " + " ".join(f"{lbl:>9s}" for lbl in labels)
    rows = [header]
    for lbl, row in zip(labels, cm):
        rows.append(f"  gold {lbl:7s}" + " ".join(f"{val:9d}" for val in row))
    return "\n".join(rows)


def print_model_report(title: str, load_report: Dict[str, Any], metrics: Dict[str, Any]) -> None:
    """Print checkpoint loading details and evaluation metrics to stdout."""
    print("\n" + "=" * 72)
    print(f"  {title}")
    print("=" * 72)
    print("Checkpoint Loading Report:")
    print(f"  Path                       : {load_report['checkpoint']}")
    print(f"  Model Instance ID          : {load_report['model_instance_id']}")
    print(f"  Parameters (total / train) : {load_report['total_params']:,} / {load_report['trainable_params']:,}")
    print(f"  Checkpoint Tensors Loaded  : {load_report['checkpoint_tensors']} / {load_report['expected_trainable_tensors']} trainable")
    print(f"  Missing Trainable Keys     : {len(load_report['missing_trainable_keys'])} {load_report['missing_trainable_keys']}")
    print(f"  Missing Frozen Base Keys   : {load_report['missing_frozen_base_keys_count']} (base MuRIL 4L weights)")
    print(f"  Unexpected Keys            : {len(load_report['unexpected_keys'])} {load_report['unexpected_keys']}")
    print(f"  Shape Mismatches           : {len(load_report['shape_mismatches'])}")

    print("\nEvaluation Metrics (Test Set):")
    print(f"  Samples (n)                : {metrics['n']}")
    print(f"  Accuracy                   : {metrics['accuracy']:.4f} ({metrics['accuracy'] * 100:.2f}%)")
    print(f"  Macro F1                   : {metrics['macro_f1']:.4f}")
    print(f"  Weighted F1                : {metrics['weighted_f1']:.4f}")
    print(f"  Cohen's Kappa              : {metrics['cohen_kappa']:.4f}")

    print("\nPer-Class Metrics:")
    print(f"  {'Class':10s} {'Precision':>10s} {'Recall':>10s} {'F1':>10s} {'Support':>10s}")
    for lbl in LABELS:
        pc = metrics["per_class"][lbl]
        print(
            f"  {lbl:10s} {pc['precision']:10.4f} {pc['recall']:10.4f} "
            f"{pc['f1']:10.4f} {pc['support']:10d}"
        )

    print("\nConfusion Matrix (rows=gold, cols=pred):")
    print(format_confusion_matrix(metrics["confusion_matrix"], LABELS))


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only comparison of KD vs No-KD student checkpoints on the test split."
    )
    parser.add_argument("--splits-path", type=Path, default=DEFAULT_SPLITS_PATH)
    parser.add_argument("--kd-checkpoint", type=Path, default=DEFAULT_KD_CKPT)
    parser.add_argument("--nokd-checkpoint", type=Path, default=DEFAULT_NOKD_CKPT)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=64)
    args = parser.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    test_rows = load_test_split(args.splits_path)
    clean_texts = [preprocess(r["text"], variant="minimal").text for r in test_rows]
    gold_labels = [str(r["label"]) for r in test_rows]
    tokenizer = load_tokenizer(ENCODER_NAME)

    print("=" * 72)
    print("  EcoStance Student Checkpoint Evaluation (Read-Only)")
    print("=" * 72)
    print(f"  Device         : {device.upper()}")
    print(f"  Encoder        : {ENCODER_NAME} (keep_layers=4, LoRA r=8, pooling=mean)")
    print(f"  Test Split     : {args.splits_path} (n={len(test_rows)})")
    print(f"  Preprocessing  : variant='minimal', max_length={args.max_length}")

    kd_model, kd_load = load_student_checkpoint(args.kd_checkpoint, device=device)
    nokd_model, nokd_load = load_student_checkpoint(args.nokd_checkpoint, device=device)
    if kd_model is nokd_model:
        raise RuntimeError("KD and No-KD models must be independently instantiated.")

    kd_metrics, kd_preds = evaluate_checkpoint(
        kd_model, clean_texts, gold_labels, tokenizer, device,
        batch_size=args.batch_size, max_length=args.max_length,
    )
    nokd_metrics, nokd_preds = evaluate_checkpoint(
        nokd_model, clean_texts, gold_labels, tokenizer, device,
        batch_size=args.batch_size, max_length=args.max_length,
    )

    print_model_report("Student KD Checkpoint (lora_adapter_kd.pt)", kd_load, kd_metrics)
    print_model_report("Student No-KD Checkpoint (lora_adapter_nokd.pt)", nokd_load, nokd_metrics)

    macro_f1_diff = nokd_metrics["macro_f1"] - kd_metrics["macro_f1"]
    acc_diff = nokd_metrics["accuracy"] - kd_metrics["accuracy"]
    agreement = sum(1 for a, b in zip(kd_preds, nokd_preds) if a == b)
    nokd_only_ok = sum(1 for g, k, nk in zip(gold_labels, kd_preds, nokd_preds) if k != g and nk == g)
    kd_only_ok = sum(1 for g, k, nk in zip(gold_labels, kd_preds, nokd_preds) if k == g and nk != g)

    print("\n" + "=" * 72)
    print("  Comparison Summary (No-KD vs KD)")
    print("=" * 72)
    print(f"  Independent Models Confirmed : {kd_load['model_instance_id']} != {nokd_load['model_instance_id']}")
    print(f"  KD   Accuracy / Macro F1     : {kd_metrics['accuracy']:.4f} / {kd_metrics['macro_f1']:.4f}")
    print(f"  NoKD Accuracy / Macro F1     : {nokd_metrics['accuracy']:.4f} / {nokd_metrics['macro_f1']:.4f}")
    print(f"  Delta Accuracy (No-KD - KD)  : {acc_diff:+.4f} ({acc_diff * 100:+.2f} pp)")
    print(f"  Delta Macro F1 (No-KD - KD)  : {macro_f1_diff:+.4f} ({macro_f1_diff * 100:+.2f} pp)")
    print(f"  Prediction Agreement         : {agreement} / {len(test_rows)} ({agreement / len(test_rows) * 100:.2f}%)")
    print(f"  Discordant Correct           : No-KD only={nokd_only_ok}, KD only={kd_only_ok}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
