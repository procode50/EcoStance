"""Train the 4-layer CompactStudentSLM on the full multilingual Indic + English climate stance dataset.

Saves the trained LoRA + StanceHead checkpoint to `models/student/lora_adapter_kd.pt`
and updates `models/student/model_card.json` with validation/test metrics.

Usage:
    python -m src.training.train_indic_student
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.model_loader import CompactStudentSLM, LABELS, LABEL2ID
from src.data.dataset_loader import load_custom, load_gwstance
from src.data.generate_indic_dataset import main as generate_indic_main
from src.data.preprocessing import preprocess
from src.data.splitting import group_stratified_split
from src.evaluation.metrics import compute_metrics

# Targeted Hinglish / Banglish / English causal vs dismissal examples to sharpen boundary cases
EXTRA_MULTILINGUAL_EXAMPLES: List[Dict[str, str]] = [
    {"id": "extra_001", "text": "ye sab global warming ki wajah se hai", "label": "FAVOUR", "language": "Hindi", "script": "Latin"},
    {"id": "extra_002", "text": "yeh sab climate change ki wajah se ho raha hai", "label": "FAVOUR", "language": "Hindi", "script": "Latin"},
    {"id": "extra_003", "text": "itni garmi global warming ki wajah se hi badh rahi hai", "label": "FAVOUR", "language": "Hindi", "script": "Latin"},
    {"id": "extra_004", "text": "barish aur baadh sab climate change ka asar hai", "label": "FAVOUR", "language": "Hindi", "script": "Latin"},
    {"id": "extra_005", "text": "global warming bahut khatarnak hai humare liye", "label": "FAVOUR", "language": "Hindi", "script": "Latin"},
    {"id": "extra_006", "text": "shob kichu global warming er jonno hocche", "label": "FAVOUR", "language": "Bengali", "script": "Latin"},
    {"id": "extra_007", "text": "ei gorom ar bonna climate change er karonei", "label": "FAVOUR", "language": "Bengali", "script": "Latin"},
    {"id": "extra_008", "text": "global warming bekar h kuch nahi hota isse", "label": "AGAINST", "language": "Hindi", "script": "Latin"},
    {"id": "extra_009", "text": "global warming sab jhooth hai koi khatra nahi", "label": "AGAINST", "language": "Hindi", "script": "Latin"},
    {"id": "extra_010", "text": "climate change ekta fraud ar myth matro", "label": "AGAINST", "language": "Bengali", "script": "Latin"},
    {"id": "extra_011", "text": "global warming kono bishoy na shob natok", "label": "AGAINST", "language": "Bengali", "script": "Latin"},
    {"id": "extra_012", "text": "aaj ka mausam kaisa hai dilli mein", "label": "NONE", "language": "Hindi", "script": "Latin"},
    {"id": "extra_013", "text": "ajke kolkatar temperature koto degree", "label": "NONE", "language": "Bengali", "script": "Latin"},
]


class StanceDataset(Dataset):
    def __init__(self, rows: List[Dict], tokenizer: AutoTokenizer, max_length: int = 64):
        self.texts = [preprocess(r["text"], variant="minimal").text for r in rows]
        self.labels = [LABEL2ID[r["label"]] for r in rows]
        self.enc = tokenizer(
            self.texts,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return {
            "input_ids": self.enc["input_ids"][idx],
            "attention_mask": self.enc["attention_mask"][idx],
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def evaluate(model: CompactStudentSLM, loader: DataLoader, device: str) -> Dict:
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for batch in loader:
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            preds = logits.argmax(dim=-1).cpu().tolist()
            y_pred.extend(LABELS[p] for p in preds)
            y_true.extend(LABELS[t] for t in batch["label"].tolist())
    return compute_metrics(y_true, y_pred)


def main() -> None:
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] Training CompactStudentSLM on device: {device.upper()}")

    # 1. Load Indic dataset (generate if missing)
    indic_rows = load_custom(include_non_human=True)
    if not indic_rows:
        generate_indic_main()
        indic_rows = load_custom(include_non_human=True)

    # 2. Load balanced English GWStance subset so English stays strong
    en_rows = []
    try:
        gw = load_gwstance(drop_screening=True)
        for lbl in LABELS:
            subset = [r for r in gw if r["label"] == lbl]
            random.shuffle(subset)
            en_rows.extend(subset[:160])
    except FileNotFoundError:
        print("[!] GWSD.tsv not found; training solely on Indic corpus.")

    all_rows = indic_rows + en_rows + EXTRA_MULTILINGUAL_EXAMPLES
    splits, report = group_stratified_split(all_rows, fractions=(0.75, 0.125, 0.125), seed=42)
    train_rows, val_rows, test_rows = splits["train"], splits["val"], splits["test"]
    print(f"[+] Dataset: total={len(all_rows)} | train={len(train_rows)} val={len(val_rows)} test={len(test_rows)}")

    try:
        tokenizer = AutoTokenizer.from_pretrained("google/muril-base-cased", local_files_only=True)
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained("google/muril-base-cased")
    train_loader = DataLoader(StanceDataset(train_rows, tokenizer), batch_size=32, shuffle=True)
    val_loader = DataLoader(StanceDataset(val_rows, tokenizer), batch_size=64)
    test_loader = DataLoader(StanceDataset(test_rows, tokenizer), batch_size=64)

    model = CompactStudentSLM(encoder_name="google/muril-base-cased", keep_layers=4, r=8).to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW(trainable_params, lr=6e-4, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()

    epochs = 4
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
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
            loss = criterion(logits, batch["label"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            total_loss += float(loss.item())

        val_metrics = evaluate(model, val_loader, device)
        scheduler.step()
        avg_loss = total_loss / max(len(train_loader), 1)
        print(
            f"Epoch {epoch}/{epochs} | loss={avg_loss:.4f} | "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} | val_acc={val_metrics['accuracy']:.4f}"
        )
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in trainable_names}

    if best_state is not None:
        model.load_state_dict(best_state, strict=False)

    test_metrics = evaluate(model, test_loader, device)
    elapsed = round(time.time() - t0, 1)
    print(f"\n[+] Best Test Macro F1: {test_metrics['macro_f1']:.4f} | Accuracy: {test_metrics['accuracy']:.4f} ({elapsed}s)")

    ckpt_path = ROOT / "models" / "student" / "lora_adapter_kd.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, ckpt_path)
    print(f"[+] Saved updated adapter checkpoint to: {ckpt_path}")

    total_p, train_p = model.count_parameters()
    card = {
        "base_model": "google/muril-base-cased",
        "layers": 4,
        "pooling": "mean",
        "adapters": "LoRA r=8 q/v + head",
        "trainable_params": train_p,
        "total_params": total_p,
        "distilled": True,
        "epochs": epochs,
        "train_samples": len(train_rows),
        "test": {k: v for k, v in test_metrics.items() if not str(k).startswith("_")},
    }
    card_path = ROOT / "models" / "student" / "model_card.json"
    card_path.write_text(json.dumps(card, indent=2), encoding="utf-8")
    print(f"[+] Updated model card: {card_path}")


if __name__ == "__main__":
    main()

