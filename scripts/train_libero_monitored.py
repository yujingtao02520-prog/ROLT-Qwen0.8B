#!/usr/bin/env python3
"""Train RoLT on LIBERO with token-level loss, module gradient norm, and throughput telemetry.

Usage (single RTX 5090):
    python scripts/train_libero_monitored.py --config configs/libero_0.8b_3000steps.yaml
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rolt.libero.collator import Collator  # noqa: E402
from rolt.libero.dataset import LiberoDataset  # noqa: E402
from rolt.libero.model import load_model, load_processor  # noqa: E402
from rolt.libero.monitoring import DiagnosticCallback, MonitoredRoltTrainer  # noqa: E402
from rolt.libero.trainer import LiberoArguments, resolve_resume  # noqa: E402
from trl import SFTConfig, TrlParser  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def write_stats(output_dir: str, stats: dict) -> None:
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "dataset_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)


def main() -> None:
    args, training_args = TrlParser(dataclass_types=[LiberoArguments, SFTConfig]).parse_args_and_config()
    training_args.dataloader_drop_last = True
    training_args.dataloader_persistent_workers = training_args.dataloader_num_workers > 0
    training_args.dataloader_pin_memory = training_args.dataloader_num_workers == 0
    training_args.max_length = None
    training_args.remove_unused_columns = False
    training_args.dataset_kwargs = {"skip_prepare_dataset": True}

    model = load_model(args.model_id)
    processor = load_processor(args.model_id)
    dataset = LiberoDataset(
        args.root,
        history=args.history,
        history_stride=args.history_stride,
        brightness=args.brightness,
        contrast=args.contrast,
        saturation=args.saturation,
        hue=args.hue,
        tau=args.tau,
        rot_per_mm=args.rot_per_mm,
        control_hz=args.control_hz,
        plan_horizon=args.plan_horizon,
        forced_start_max=args.forced_start_max,
        forced_start_prob=args.forced_start_prob,
    )
    if int(os.environ.get("RANK", "0")) == 0:
        write_stats(training_args.output_dir, args.stats())

    trainer = MonitoredRoltTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=Collator(processor),
        processing_class=processor,
        callbacks=[DiagnosticCallback(training_args.output_dir)],
    )
    trainer.train(resume_from_checkpoint=resolve_resume(training_args))

    final_dir = os.path.join(training_args.output_dir, "final")
    trainer.save_model(final_dir)
    if trainer.is_world_process_zero():
        processor.save_pretrained(final_dir)
        write_stats(final_dir, args.stats())


if __name__ == "__main__":
    main()
