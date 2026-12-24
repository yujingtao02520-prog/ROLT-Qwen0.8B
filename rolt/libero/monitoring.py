"""Training telemetry and token-level diagnostics for RoLT LIBERO reproduction.

Tracks:
- Token-category cross-entropy loss & exact-match accuracy (digit, grip, sep, sign, space, eos)
- Module-level gradient norms (vision encoder, projector/merger, LLM backbone, lm_head)
- GPU memory usage and throughput
- Persists detailed per-log-step metrics to ``<output_dir>/metrics_detail.jsonl`` and TensorBoard.
"""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from typing import Any

import torch
import torch.nn.functional as F
from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

from .trainer import RoltTrainer


def build_token_category_map(tokenizer: Any) -> dict[int, str]:
    """Map relevant plan token IDs to semantic categories for fine-grained loss tracking."""
    cat_map: dict[int, str] = {}

    def _add(strings: tuple[str, ...], cat: str) -> None:
        for s in strings:
            for tid in tokenizer.encode(s, add_special_tokens=False):
                cat_map[tid] = cat

    _add(tuple(str(d) for d in range(10)), "digit")
    _add((" ",), "space")
    _add(("-", " -"), "sign")
    _add((";", "; "), "sep")
    _add(("open", " open", "close", " close", "open;", "close;"), "grip")
    if tokenizer.eos_token_id is not None:
        cat_map[int(tokenizer.eos_token_id)] = "eos"
    return cat_map


def classify_param_module(name: str) -> str:
    """Group model parameters into vision / projector / lm_head / llm for gradient norm tracking."""
    low = name.lower()
    if "lm_head" in low:
        return "lm_head"
    if "merger" in low or "projector" in low or "mm_projector" in low or "multi_modal_projector" in low:
        return "projector"
    if "visual" in low or "vision" in low:
        return "vision"
    return "llm"


class DiagnosticCallback(TrainerCallback):
    """Logs module-level gradient norms, GPU memory, throughput, and writes metrics_detail.jsonl."""

    def __init__(self, output_dir: str) -> None:
        self.output_dir = output_dir
        self.jsonl_path = os.path.join(output_dir, "metrics_detail.jsonl")
        self._last_log_time: float | None = None
        self._last_log_step: int = 0
        self._latest_grad_norms: dict[str, float] = {}

    def on_train_begin(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs) -> None:
        os.makedirs(self.output_dir, exist_ok=True)
        self._last_log_time = time.perf_counter()
        self._last_log_step = state.global_step

    def on_pre_optimizer_step(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, model=None, **kwargs
    ) -> None:
        # Only compute per-module grad norms on steps that will be logged (or step 1).
        next_step = state.global_step + 1
        if model is None or (next_step % max(1, args.logging_steps) != 0 and next_step != 1):
            return
        sq_sums: dict[str, float] = defaultdict(float)
        for name, p in model.named_parameters():
            if p.grad is None:
                continue
            group = classify_param_module(name)
            sq_sums[group] += float(p.grad.detach().float().pow(2).sum().item())
        self._latest_grad_norms = {f"grad_norm/{k}": round(v**0.5, 5) for k, v in sq_sums.items()}

    def on_log(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, logs=None, **kwargs
    ) -> None:
        if not state.is_world_process_zero or not logs:
            return
        now = time.perf_counter()
        dt = max(1e-6, now - (self._last_log_time or now))
        dsteps = max(0, state.global_step - self._last_log_step)
        self._last_log_time = now
        self._last_log_step = state.global_step

        extra: dict[str, Any] = {}
        extra.update(self._latest_grad_norms)
        if dsteps > 0:
            global_bs = args.per_device_train_batch_size * args.gradient_accumulation_steps * max(1, args.world_size)
            extra["perf/steps_per_sec"] = round(dsteps / dt, 4)
            extra["perf/samples_per_sec"] = round((dsteps * global_bs) / dt, 2)
        if torch.cuda.is_available():
            extra["mem/allocated_gb"] = round(torch.cuda.memory_allocated() / (1024**3), 2)
            extra["mem/reserved_gb"] = round(torch.cuda.memory_reserved() / (1024**3), 2)

        logs.update(extra)
        record = {"step": state.global_step, "epoch": round(state.epoch or 0.0, 4), **logs}
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


class MonitoredRoltTrainer(RoltTrainer):
    """RoltTrainer subclass that accumulates per-token-category loss and accuracy between log steps."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        tokenizer = self.processing_class.tokenizer if hasattr(self.processing_class, "tokenizer") else self.processing_class
        self._token_cat_map = build_token_category_map(tokenizer)
        self._cat_names = ("digit", "grip", "sep", "sign", "space", "eos", "other")
        self._cat_to_idx = {c: i for i, c in enumerate(self._cat_names)}
        # Lookup tensor built lazily on the model's device.
        self._cat_lut: torch.Tensor | None = None
        self._accum_loss = [0.0] * len(self._cat_names)
        self._accum_correct = [0] * len(self._cat_names)
        self._accum_count = [0] * len(self._cat_names)

    def _get_cat_lut(self, vocab_size: int, device: torch.device) -> torch.Tensor:
        if self._cat_lut is None or self._cat_lut.device != device or self._cat_lut.numel() < vocab_size:
            other_idx = self._cat_to_idx["other"]
            lut = torch.full((vocab_size,), other_idx, dtype=torch.long, device=device)
            for tid, cat in self._token_cat_map.items():
                if 0 <= tid < vocab_size:
                    lut[tid] = self._cat_to_idx[cat]
            self._cat_lut = lut
        return self._cat_lut

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        loss, outputs = super().compute_loss(model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch)
        if model.training and "labels" in inputs and hasattr(outputs, "logits") and outputs.logits is not None:
            with torch.no_grad():
                logits = outputs.logits[:, :-1, :]
                labels = inputs["labels"][:, 1:]
                valid = labels != -100
                if valid.any():
                    v_logits = logits[valid]
                    v_labels = labels[valid]
                    tok_loss = F.cross_entropy(v_logits.float(), v_labels, reduction="none")
                    preds = v_logits.argmax(dim=-1)
                    correct = preds == v_labels
                    lut = self._get_cat_lut(v_logits.shape[-1], v_labels.device)
                    cats = lut[v_labels]
                    for idx in range(len(self._cat_names)):
                        m = cats == idx
                        n = int(m.sum().item())
                        if n > 0:
                            self._accum_loss[idx] += float(tok_loss[m].sum().item())
                            self._accum_correct[idx] += int(correct[m].sum().item())
                            self._accum_count[idx] += n
        return (loss, outputs) if return_outputs else loss

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        total_n = sum(self._accum_count)
        if total_n > 0:
            total_correct = sum(self._accum_correct)
            logs["tok_acc/overall"] = round(total_correct / total_n, 4)
            for idx, name in enumerate(self._cat_names):
                n = self._accum_count[idx]
                if n > 0:
                    logs[f"tok_loss/{name}"] = round(self._accum_loss[idx] / n, 4)
                    logs[f"tok_acc/{name}"] = round(self._accum_correct[idx] / n, 4)
            self._accum_loss = [0.0] * len(self._cat_names)
            self._accum_correct = [0] * len(self._cat_names)
            self._accum_count = [0] * len(self._cat_names)
        super().log(logs, start_time)
