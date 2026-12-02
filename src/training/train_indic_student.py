"""Train all MuRIL-based stance models on the combined Indic + English corpus.

Stages:
  teacher       12-layer MuRIL + LoRA (r=8) -> models/teacher/lora_adapter.pt + soft targets
  student_nokd  4-layer CompactStudentSLM (hard CE only) -> models/student/lora_adapter_nokd.pt
  student_kd    4-layer CompactStudentSLM (CE + KL distillation from teacher) -> models/student/lora_adapter_kd.pt
  all           Runs teacher -> student_nokd -> student_kd sequentially with memory cleanup

Usage:
    python -m src.training.train_indic_student --stage teacher
    python -m src.training.train_indic_student --stage student_nokd
    python -m src.training.train_indic_student --stage student_kd
    python -m src.training.train_indic_student --stage all
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.model_loader import CompactStudentSLM, LABELS, LABEL2ID
from src.data.dataset_loader import load_custom
from src.data.preprocessing import preprocess
from src.data.splitting import group_stratified_split
from src.evaluation.metrics import compute_metrics, per_language_report
from src.utils.registry import log_experiment


class StanceDataset(Dataset):
    def __init__(
        self,
        rows: List[Dict],
        tokenizer: AutoTokenizer,
        max_length: int = 64,
        soft_targets: Optional[np.ndarray] = None,
    ):
        self.texts = [preprocess(r["text"], variant="minimal").text for r in rows]
        self.labels = [LABEL2ID[r["label"]] for r in rows]
        self.soft_targets = soft_targets
        self.enc = tokenizer(
            self.texts,
            padding=False,
            truncation=True,
            max_length=max_length,
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict:
        item = {
            "input_ids": self.enc["input_ids"][idx],
            "attention_mask": self.enc["attention_mask"][idx],
            "label": self.labels[idx],
        }
        if self.soft_targets is not None:
            item["soft"] = self.soft_targets[idx]
        return item


def dynamic_collate(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids, attention_mask, labels = [], [], []
    has_soft = "soft" in batch[0]
    softs = []
    for x in batch:
        pad_len = max_len - len(x["input_ids"])
        input_ids.append(x["input_ids"] + [0] * pad_len)
        attention_mask.append(x["attention_mask"] + [0] * pad_len)
        labels.append(x["label"])
        if has_soft:
            softs.append(x["soft"])
    out = {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "label": torch.tensor(labels, dtype=torch.long),
    }
    if has_soft:
        out["soft"] = torch.tensor(np.asarray(softs, dtype=np.float32), dtype=torch.float32)
    return out


def load_unified_splits() -> Tuple[List[Dict], List[Dict], List[Dict]]:
    splits_path = ROOT / "data" / "splits" / "indic_climate_splits.json"
    if splits_path.exists():
        data = json.loads(splits_path.read_text(encoding="utf-8"))
        sp = data["splits"]
        return sp["train"], sp["val"], sp["test"]

    rows = load_custom(include_non_human=True)
    if not rows:
        raise FileNotFoundError("No datasets found in data/raw/custom_climate_dataset/")
    splits, report = group_stratified_split(rows, fractions=(0.75, 0.125, 0.125), seed=42)
    splits_path.parent.mkdir(parents=True, exist_ok=True)
    splits_path.write_text(
        json.dumps({"name": "indic_climate_combined_group_stratified", "report": report.to_dict(), "splits": splits},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return splits["train"], splits["val"], splits["test"]


def load_local_tokenizer() -> AutoTokenizer:
    try:
        return AutoTokenizer.from_pretrained("google/muril-base-cased", local_files_only=True)
    except OSError:
        return AutoTokenizer.from_pretrained("google/muril-base-cased")


@torch.no_grad()
def predict_probs(model: CompactStudentSLM, loader: DataLoader, device: str) -> Tuple[List[str], List[str], np.ndarray]:
    model.eval()
    y_true, y_pred, probs_list = [], [], []
    for batch in loader:
        logits = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
        )
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        preds = probs.argmax(axis=-1).tolist()
        probs_list.append(probs)
        y_pred.extend(LABELS[p] for p in preds)
        y_true.extend(LABELS[t] for t in batch["label"].tolist())
    return y_true, y_pred, np.vstack(probs_list)


def evaluate(model: CompactStudentSLM, loader: DataLoader, rows: List[Dict], device: str) -> Tuple[Dict, Dict, np.ndarray]:
    y_true, y_pred, probs = predict_probs(model, loader, device)
    metrics = compute_metrics(y_true, y_pred)
    per_lang = per_language_report(rows, y_true, y_pred)
    return metrics, per_lang, probs


def train_stage(
    stage_name: str,
    keep_layers: int,
    epochs: int,
    lr: float,
    train_rows: List[Dict],
    val_rows: List[Dict],
    test_rows: List[Dict],
    tokenizer: AutoTokenizer,
    device: str,
    soft_train: Optional[np.ndarray] = None,
    temperature: float = 2.0,
    alpha: float = 0.5,
    beta: float = 0.5,
) -> Dict:
    print(f"\n[*] === Stage: {stage_name} (layers={keep_layers}, epochs={epochs}, kd={soft_train is not None}) ===", flush=True)
    train_loader = DataLoader(
        StanceDataset(train_rows, tokenizer, soft_targets=soft_train),
        batch_size=32, shuffle=True, collate_fn=dynamic_collate,
    )
    val_loader = DataLoader(StanceDataset(val_rows, tokenizer), batch_size=64, collate_fn=dynamic_collate)
    test_loader = DataLoader(StanceDataset(test_rows, tokenizer), batch_size=64, collate_fn=dynamic_collate)

    model = CompactStudentSLM(encoder_name="google/muril-base-cased", keep_layers=keep_layers, r=8).to(device)
    total_p, train_p = model.count_parameters()
    print(f"[+] Model params: total={total_p:,} | trainable={train_p:,}", flush=True)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    best_val_f1 = -1.0
    best_state = None
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            ce_loss = criterion(logits, batch["label"].to(device))
            if "soft" in batch:
                t_probs = batch["soft"].to(device).clamp(min=1e-8)
                t_log_probs = torch.log(t_probs)
                s_log_probs = F.log_softmax(logits / temperature, dim=-1)
                # Note: temperature-scaled KL distillation
                t_probs_T = F.softmax(t_log_probs / temperature, dim=-1)
                kl_loss = F.kl_div(s_log_probs, t_probs_T, reduction="batchmean") * (temperature ** 2)
                loss = alpha * ce_loss + beta * kl_loss
            else:
                loss = ce_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            total_loss += float(loss.item())

        scheduler.step()
        val_metrics, _, _ = evaluate(model, val_loader, val_rows, device)
        avg_loss = total_loss / max(len(train_loader), 1)
        print(
            f"[{stage_name}] Epoch {epoch}/{epochs} | loss={avg_loss:.4f} | "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} | val_acc={val_metrics['accuracy']:.4f}",
            flush=True,
        )
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in trainable_names}

    if best_state is not None:
        model.load_state_dict(best_state, strict=False)

    test_metrics, test_per_lang, _ = evaluate(model, test_loader, test_rows, device)
    elapsed = round(time.time() - t0, 1)

    # Benchmark single-item CPU latency
    model.eval()
    sample_enc = tokenizer(test_rows[0]["text"], truncation=True, max_length=64, return_tensors="pt")
    with torch.no_grad():
        for _ in range(5):
            model(input_ids=sample_enc["input_ids"].to(device), attention_mask=sample_enc["attention_mask"].to(device))
        lat_times = []
        for _ in range(30):
            ts = time.perf_counter()
            model(input_ids=sample_enc["input_ids"].to(device), attention_mask=sample_enc["attention_mask"].to(device))
            lat_times.append((time.perf_counter() - ts) * 1000)
    median_lat_ms = round(float(np.median(lat_times)), 2)

    print(
        f"[+] {stage_name} Test Macro F1: {test_metrics['macro_f1']:.4f} | Acc: {test_metrics['accuracy']:.4f} | "
        f"Hindi F1: {test_per_lang.get('Hindi', {}).get('macro_f1', 0):.4f} | "
        f"Bengali F1: {test_per_lang.get('Bengali', {}).get('macro_f1', 0):.4f} | "
        f"English F1: {test_per_lang.get('English', {}).get('macro_f1', 0):.4f} | "
        f"p50={median_lat_ms}ms ({elapsed}s)",
        flush=True,
    )

    # Export soft targets if this is the teacher
    soft_exports = None
    if stage_name == "teacher":
        print("[*] Exporting teacher soft probability targets for offline KD...", flush=True)
        tr_eval_loader = DataLoader(StanceDataset(train_rows, tokenizer), batch_size=64, shuffle=False, collate_fn=dynamic_collate)
        _, _, p_tr = predict_probs(model, tr_eval_loader, device)
        _, _, p_va = predict_probs(model, val_loader, device)
        _, _, p_te = predict_probs(model, test_loader, device)
        soft_exports = {"train": p_tr, "val": p_va, "test": p_te}

    # Log to experiment registry
    log_experiment(
        model=stage_name,
        model_params=total_p,
        dataset="indic_combined",
        split_strategy="group_stratified",
        n_train=len(train_rows),
        n_val=len(val_rows),
        n_test=len(test_rows),
        preprocessing="minimal",
        loss="ce+kl" if soft_train is not None else "ce",
        lr=lr,
        batch_size=32,
        epochs=epochs,
        seed=42,
        distill_T=temperature if soft_train is not None else "",
        distill_alpha=alpha if soft_train is not None else "",
        distill_beta=beta if soft_train is not None else "",
        peft="lora_r8",
        macro_f1=test_metrics["macro_f1"],
        accuracy=test_metrics["accuracy"],
        weighted_f1=test_metrics["weighted_f1"],
        f1_favour=test_metrics["per_class"]["FAVOUR"]["f1"],
        f1_against=test_metrics["per_class"]["AGAINST"]["f1"],
        f1_none=test_metrics["per_class"]["NONE"]["f1"],
        hindi_f1=test_per_lang.get("Hindi", {}).get("macro_f1"),
        bengali_f1=test_per_lang.get("Bengali", {}).get("macro_f1"),
        english_f1=test_per_lang.get("English", {}).get("macro_f1"),
        train_seconds=elapsed,
        infer_ms_per_item=median_lat_ms,
        notes=f"layers={keep_layers}; val_macro_f1={best_val_f1:.4f}",
    )

    result = {
        "stage": stage_name,
        "layers": keep_layers,
        "total_params": total_p,
        "trainable_params": train_p,
        "epochs": epochs,
        "train_seconds": elapsed,
        "latency_ms": median_lat_ms,
        "val_macro_f1": round(best_val_f1, 4),
        "test": test_metrics,
        "per_language": {lang: {k: v for k, v in m.items() if k != "confusion_matrix"} for lang, m in test_per_lang.items()},
        "state": best_state,
        "soft_exports": soft_exports,
    }
    del model
    gc.collect()
    return result


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["teacher", "student_nokd", "student_kd", "all"], default="all")
    args = ap.parse_args(argv)

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(4)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] Device: {device.upper()}")

    train_rows, val_rows, test_rows = load_unified_splits()
    print(f"[+] Loaded unified splits: train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)}")
    tokenizer = load_local_tokenizer()

    res_dir = ROOT / "experiments" / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    soft_npz = res_dir / "teacher_soft_targets.npz"

    if args.stage in ("teacher", "all"):
        t_res = train_stage(
            "teacher", keep_layers=12, epochs=2, lr=5e-4,
            train_rows=train_rows, val_rows=val_rows, test_rows=test_rows,
            tokenizer=tokenizer, device=device,
        )
        t_ckpt = ROOT / "models" / "teacher" / "lora_adapter.pt"
        t_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(t_res["state"], t_ckpt)
        np.savez_compressed(soft_npz, **t_res["soft_exports"])
        t_card = {
            "base_model": "google/muril-base-cased",
            "layers": 12,
            "pooling": "mean",
            "adapters": "LoRA r=8 q/v + head",
            "trainable_params": t_res["trainable_params"],
            "total_params": t_res["total_params"],
            "epochs": t_res["epochs"],
            "train_samples": len(train_rows),
            "latency_ms": t_res["latency_ms"],
            "test": t_res["test"],
            "per_language": t_res["per_language"],
        }
        (ROOT / "models" / "teacher" / "model_card.json").write_text(json.dumps(t_card, indent=2), encoding="utf-8")
        print(f"[+] Saved teacher checkpoint & soft targets -> {t_ckpt}")

    if args.stage in ("student_nokd", "all"):
        nokd_res = train_stage(
            "student_nokd", keep_layers=4, epochs=4, lr=6e-4,
            train_rows=train_rows, val_rows=val_rows, test_rows=test_rows,
            tokenizer=tokenizer, device=device,
        )
        nokd_ckpt = ROOT / "models" / "student" / "lora_adapter_nokd.pt"
        nokd_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(nokd_res["state"], nokd_ckpt)
        (res_dir / "student_nokd_metrics.json").write_text(
            json.dumps({k: v for k, v in nokd_res.items() if k not in ("state", "soft_exports")}, indent=2),
            encoding="utf-8",
        )
        print(f"[+] Saved standalone student checkpoint -> {nokd_ckpt}")

    if args.stage in ("student_kd", "all"):
        soft_train = None
        if soft_npz.exists():
            soft_train = np.load(soft_npz)["train"]
            print(f"[+] Loaded teacher soft targets for KD: {soft_train.shape}")
        else:
            print("[!] Teacher soft targets not found; training student_kd with hard labels only.")

        kd_res = train_stage(
            "student_kd", keep_layers=4, epochs=4, lr=7e-4,
            train_rows=train_rows, val_rows=val_rows, test_rows=test_rows,
            tokenizer=tokenizer, device=device, soft_train=soft_train,
            temperature=2.0, alpha=0.7, beta=0.3,
        )
        kd_ckpt = ROOT / "models" / "student" / "lora_adapter_kd.pt"
        kd_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(kd_res["state"], kd_ckpt)

        no_kd_test = None
        if (res_dir / "student_nokd_metrics.json").exists():
            no_kd_test = json.loads((res_dir / "student_nokd_metrics.json").read_text(encoding="utf-8")).get("test")

        card = {
            "base_model": "google/muril-base-cased",
            "layers": 4,
            "pooling": "mean",
            "adapters": "LoRA r=8 q/v + head",
            "trainable_params": kd_res["trainable_params"],
            "total_params": kd_res["total_params"],
            "distilled": soft_train is not None,
            "temperature": 2.0,
            "alpha": 0.7,
            "beta": 0.3,
            "epochs": kd_res["epochs"],
            "train_samples": len(train_rows),
            "latency_ms": kd_res["latency_ms"],
            "test": kd_res["test"],
            "per_language": kd_res["per_language"],
            "no_kd_test": no_kd_test,
        }
        card_path = ROOT / "models" / "student" / "model_card.json"
        card_path.write_text(json.dumps(card, indent=2), encoding="utf-8")
        print(f"[+] Saved distilled student checkpoint & model card -> {kd_ckpt}")


if __name__ == "__main__":
    main()
