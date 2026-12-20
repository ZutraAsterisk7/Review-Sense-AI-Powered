"""Multilingual Transformer (DistilmBERT) fine-tuning and inference for bilingual sentiment.

Optimized for 4 GB VRAM GPUs (such as NVIDIA RTX 2050) using FP16 mixed precision,
`max_length=128`, gradient clipping, class-weighted CrossEntropyLoss, and best
validation Macro-F1 checkpointing, with seamless CPU fallback.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from config.settings import (
    DEFAULT_TRANSFORMER_CHECKPOINT,
    ID_TO_SENTIMENT,
    SENTIMENT_TO_ID,
    TRANSFORMER_SENTIMENT_DIR,
)


def set_global_seed(seed: int = 42) -> None:
    """Set Python, NumPy, and PyTorch seeds for reproducible fine-tuning."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class BilingualReviewDataset(Dataset):
    """Lightweight PyTorch Dataset tokenizing bilingual review strings on the fly."""

    def __init__(
        self,
        texts: list[str],
        labels: list[int] | None,
        tokenizer: Any,
        max_length: int = 128,
    ) -> None:
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = (
            torch.tensor(labels, dtype=torch.long) if labels is not None else None
        )

    def __len__(self) -> int:
        return int(self.encodings["input_ids"].shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {k: v[idx] for k, v in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = self.labels[idx]
        return item


@dataclass
class TransformerTrainSummary:
    """Training history and hardware metadata from fine-tuning."""

    checkpoint_Source: str
    device_used: str
    fp16_enabled: bool
    epochs: int
    best_epoch: int
    best_val_macro_f1: float
    total_train_seconds: float
    epoch_history: list[dict[str, float]]


def _compute_balanced_class_weights(labels: list[int], num_classes: int = 3) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    total = float(len(labels))
    weights = total / (num_classes * np.maximum(counts, 1.0))
    return torch.tensor(weights, dtype=torch.float32)


def fine_tune_transformer_sentiment(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    output_dir: Path = TRANSFORMER_SENTIMENT_DIR,
    pretrained_name: str = DEFAULT_TRANSFORMER_CHECKPOINT,
    epochs: int = 3,
    train_batch_size: int = 16,
    eval_batch_size: int = 32,
    max_length: int = 128,
    learning_rate: float = 3e-5,
    weight_decay: float = 0.01,
    freeze_large_embeddings: bool = True,
    initial_best_val_f1: float = -1.0,
    epoch_offset: int = 0,
    prior_history: list[dict[str, float]] | None = None,
    prior_train_seconds: float = 0.0,
    seed: int = 42,
) -> TransformerTrainSummary:
    """Fine-tune a Multilingual Transformer for 3-class sentiment and save best checkpoint."""
    set_global_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = device.type == "cuda"

    tokenizer = AutoTokenizer.from_pretrained(pretrained_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        pretrained_name,
        num_labels=len(SENTIMENT_TO_ID),
        id2label={int(k): v for k, v in ID_TO_SENTIMENT.items()},
        label2id={k: int(v) for k, v in SENTIMENT_TO_ID.items()},
    )

    total_params = sum(p.numel() for p in model.parameters())
    if freeze_large_embeddings and total_params > 180_000_000:
        # Freeze 250k-vocab embedding table on 278M XLM-RoBERTa models so 12 encoder
        # layers + classification head (~86M params) fit comfortably in <1.8 GB VRAM
        # on 4 GB GPUs without catastrophic forgetting of multilingual subwords.
        for name, param in model.named_parameters():
            if "embeddings." in name:
                param.requires_grad = False

    model.to(device)

    train_texts = train_df["clean_text_transformer"].astype(str).tolist()
    train_labels = train_df["sentiment_id"].astype(int).tolist()
    val_texts = val_df["clean_text_transformer"].astype(str).tolist()
    val_labels = val_df["sentiment_id"].astype(int).tolist()

    train_ds = BilingualReviewDataset(
        train_texts, train_labels, tokenizer=tokenizer, max_length=max_length
    )
    val_ds = BilingualReviewDataset(
        val_texts, val_labels, tokenizer=tokenizer, max_length=max_length
    )

    train_loader = DataLoader(train_ds, batch_size=train_batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=eval_batch_size, shuffle=False)

    class_weights = _compute_balanced_class_weights(train_labels).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=learning_rate, weight_decay=weight_decay
    )
    total_steps = max(1, len(train_loader) * epochs)
    warmup_steps = int(0.10 * total_steps)

    def _lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        return max(
            0.0,
            float(total_steps - current_step)
            / float(max(1, total_steps - warmup_steps)),
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    best_val_f1 = initial_best_val_f1
    best_epoch = max(1, epoch_offset)
    history: list[dict[str, float]] = list(prior_history or [])
    start_time = time.perf_counter()

    output_dir.mkdir(parents=True, exist_ok=True)
    total_target_epochs = epoch_offset + epochs

    for ep_idx in range(1, epochs + 1):
        epoch = epoch_offset + ep_idx
        epoch_t0 = time.perf_counter()
        model.train()
        running_loss = 0.0

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            labels = batch["labels"].to(device)
            inputs = {
                k: v.to(device) for k, v in batch.items() if k != "labels"
            }

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                outputs = model(**inputs)
                loss = criterion(outputs.logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if not use_fp16 or scaler.get_scale() >= scale_before:
                scheduler.step()

            running_loss += float(loss.item()) * len(labels)

        avg_train_loss = running_loss / max(1, len(train_ds))

        # Validation evaluation
        model.eval()
        val_loss_sum = 0.0
        val_preds: list[int] = []
        with torch.no_grad():
            for batch in val_loader:
                labels = batch["labels"].to(device)
                inputs = {
                    k: v.to(device) for k, v in batch.items() if k != "labels"
                }
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                    outputs = model(**inputs)
                    v_loss = criterion(outputs.logits, labels)
                val_loss_sum += float(v_loss.item()) * len(labels)
                preds = torch.argmax(outputs.logits, dim=-1).cpu().tolist()
                val_preds.extend(preds)

        avg_val_loss = val_loss_sum / max(1, len(val_ds))
        val_acc = float(accuracy_score(val_labels, val_preds))
        val_macro_f1 = float(f1_score(val_labels, val_preds, average="macro"))
        epoch_sec = time.perf_counter() - epoch_t0

        epoch_record = {
            "epoch": float(epoch),
            "train_loss": round(avg_train_loss, 4),
            "val_loss": round(avg_val_loss, 4),
            "val_accuracy": round(val_acc, 4),
            "val_macro_f1": round(val_macro_f1, 4),
            "seconds": round(epoch_sec, 2),
        }
        history.append(epoch_record)
        print(
            f"  [Transformer Epoch {epoch}/{total_target_epochs}] "
            f"train_loss={avg_train_loss:.4f} | val_loss={avg_val_loss:.4f} | "
            f"val_acc={val_acc:.4f} | val_macro_f1={val_macro_f1:.4f} ({epoch_sec:.1f}s)"
        )

        if val_macro_f1 > best_val_f1:
            best_val_f1 = val_macro_f1
            best_epoch = epoch
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)

    total_sec = prior_train_seconds + (time.perf_counter() - start_time)
    device_label = (
        f"cuda ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "cpu"
    )
    summary = TransformerTrainSummary(
        checkpoint_Source=str(pretrained_name),
        device_used=device_label,
        fp16_enabled=use_fp16,
        epochs=total_target_epochs,
        best_epoch=best_epoch,
        best_val_macro_f1=round(best_val_f1, 4),
        total_train_seconds=round(total_sec, 2),
        epoch_history=history,
    )
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary.__dict__, indent=2), encoding="utf-8"
    )
    return summary


class TransformerSentimentPredictor:
    """Cached inference wrapper for the fine-tuned Multilingual Transformer."""

    def __init__(
        self,
        model_dir: Path = TRANSFORMER_SENTIMENT_DIR,
        max_length: int = 128,
    ) -> None:
        self.model_dir = model_dir
        self.max_length = max_length
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_fp16 = self.device.type == "cuda"
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.to(self.device)
        self.model.eval()

    def predict_proba(
        self,
        transformer_texts: list[str],
        batch_size: int = 32,
    ) -> np.ndarray:
        """Return an (N, 3) NumPy array of softmax class probabilities [neg, neu, pos]."""
        if not transformer_texts:
            return np.zeros((0, len(SENTIMENT_TO_ID)), dtype=np.float32)

        all_probs: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(transformer_texts), batch_size):
                chunk = transformer_texts[start : start + batch_size]
                enc = self.tokenizer(
                    chunk,
                    truncation=True,
                    padding=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                with torch.amp.autocast(
                    "cuda", dtype=torch.float16, enabled=self.use_fp16
                ):
                    logits = self.model(**enc).logits
                probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
                all_probs.append(probs)

        return np.vstack(all_probs)
