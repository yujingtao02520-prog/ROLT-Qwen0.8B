#!/usr/bin/env python3
"""Run greedy text generation on real LIBERO samples with a trained RoLT checkpoint (no vLLM needed).

Compares Ground Truth plan text vs. predicted plan text, parses both with plan_codec,
and computes trajectory position error (mm), rotation error (deg), and gripper match rate.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from rolt.libero import plan_codec  # noqa: E402
from rolt.libero.dataset import LiberoDataset  # noqa: E402
from rolt.libero.model import load_model, load_processor  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="Checkpoint dir containing model weights & dataset_stats.json")
    p.add_argument("--root", default="data/libero")
    p.add_argument("--num_samples", type=int, default=20)
    p.add_argument("--out", default="outputs/analysis/predictions.json")
    args = p.parse_args()

    stats = json.loads((Path(args.model) / "dataset_stats.json").read_text(encoding="utf-8"))
    plan_cfg = stats["plan"]

    model = load_model(args.model).to("cuda").eval()
    processor = load_processor(args.model)

    ds = LiberoDataset(
        args.root,
        history=int(stats["history"]),
        history_stride=int(stats["history_stride"]),
        brightness=0.0,
        contrast=0.0,
        saturation=0.0,
        hue=0.0,
        tau=float(plan_cfg["tau"]),
        rot_per_mm=float(plan_cfg["rot_per_mm"]),
        control_hz=float(plan_cfg["control_hz"]),
        plan_horizon=int(plan_cfg["horizon"]),
        forced_start_max=0,
        forced_start_prob=0.0,
    )

    # Sample evenly across the entire dataset (covering all 4 LIBERO suites)
    indices = np.linspace(0, len(ds) - 1, args.num_samples, dtype=int).tolist()
    results = []
    pos_errs, rot_errs, grip_matches, valid_formats = [], [], [], 0

    for idx in indices:
        ex = ds[idx]
        prompt_msgs = ex["messages"][:-1]
        prompt_text = processor.apply_chat_template(
            prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False, add_vision_id=True
        )
        inputs = processor(text=[prompt_text], images=[list(ex["images"])], return_tensors="pt").to("cuda")
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=64, do_sample=False)
        pred_ids = gen[0, inputs["input_ids"].shape[1] :]
        pred_text = processor.tokenizer.decode(pred_ids, skip_special_tokens=True).strip()
        gt_text = ex["target"].strip()

        gt_plan = plan_codec.decode(gt_text, np.zeros(3), np.zeros(3), -1.0)
        pred_plan = plan_codec.decode(pred_text, np.zeros(3), np.zeros(3), -1.0)
        n = min(len(gt_plan), len(pred_plan))
        entry = {
            "idx": int(idx),
            "task": ex["messages"][1]["content"][-1]["text"],
            "gt": gt_text,
            "pred": pred_text,
            "valid_format": len(pred_plan) > 0,
            "gt_steps": len(gt_plan),
            "pred_steps": len(pred_plan),
        }
        if len(pred_plan) > 0:
            valid_formats += 1
        if n > 0:
            dp_mm = np.linalg.norm(pred_plan.pos[:n] - gt_plan.pos[:n], axis=1) * 1000.0
            r_p = Rotation.from_rotvec(pred_plan.rotvec[:n])
            r_g = Rotation.from_rotvec(gt_plan.rotvec[:n])
            dr_deg = np.linalg.norm((r_p * r_g.inv()).as_rotvec(), axis=1) * 180.0 / np.pi
            grip_acc = float(np.mean(pred_plan.grip[:n] == gt_plan.grip[:n]))
            entry["pos_err_mean_mm"] = round(float(dp_mm.mean()), 2)
            entry["rot_err_mean_deg"] = round(float(dr_deg.mean()), 2)
            entry["grip_acc"] = round(grip_acc, 3)
            pos_errs.append(float(dp_mm.mean()))
            rot_errs.append(float(dr_deg.mean()))
            grip_matches.append(grip_acc)
        results.append(entry)

    summary = {
        "model": args.model,
        "num_samples": args.num_samples,
        "valid_format_rate": round(valid_formats / max(1, args.num_samples), 3),
        "pos_err_mean_mm": round(float(np.mean(pos_errs)), 2) if pos_errs else None,
        "pos_err_median_mm": round(float(np.median(pos_errs)), 2) if pos_errs else None,
        "rot_err_mean_deg": round(float(np.mean(rot_errs)), 2) if rot_errs else None,
        "grip_acc_mean": round(float(np.mean(grip_matches)), 3) if grip_matches else None,
        "samples": results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps({k: v for k, v in summary.items() if k != "samples"}, indent=2))
    print("\n--- SAMPLE PREDICTIONS (first 6) ---")
    for s in results[:6]:
        print(f"[{s['idx']}] {s['task']}")
        print(f"  GT  : {s['gt']}")
        print(f"  PRED: {s['pred']}  (pos_err={s.get('pos_err_mean_mm')}mm, rot_err={s.get('rot_err_mean_deg')}deg, grip={s.get('grip_acc')})")


if __name__ == "__main__":
    main()
