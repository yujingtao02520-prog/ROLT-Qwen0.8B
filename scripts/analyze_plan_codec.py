#!/usr/bin/env python3
"""Analyze RoLT's adaptive keyframe text codec (plan_codec.py) across tolerance (tau) values.

Quantifies the inherent information loss (position mm, rotation deg) vs. compression ratio
(keyframes per plan, character length) on LIBERO parquet data.

Usage:
    python scripts/analyze_plan_codec.py --root data/libero --out outputs/analysis/codec
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from rolt.libero import plan_codec  # noqa: E402


def load_episodes(root: str, max_episodes: int) -> list[np.ndarray]:
    import pandas as pd

    paths = sorted(Path(root).glob("data/chunk-*/episode_*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No episode parquet files found under {root}/data")
    if max_episodes > 0:
        paths = paths[:max_episodes]
    return [np.stack(pd.read_parquet(p, columns=["actions"])["actions"].to_numpy()).astype(np.float64) for p in paths]


def evaluate_tau(episodes: list[np.ndarray], tau: float, rot_per_mm: float, horizon: int, stride: int) -> dict:
    kf_counts, char_lens, pos_errs_mm, rot_errs_deg = [], [], [], []
    examples = []
    for ep_idx, actions in enumerate(episodes):
        grip = np.where(actions[:, -1] > 0, 1.0, -1.0)
        pos, rotvec = plan_codec.commanded_path(np.zeros(3), np.zeros(3), actions)
        for t in range(0, len(pos) - horizon - 1, stride):
            p_win = pos[t : t + horizon + 1]
            r_win = rotvec[t : t + horizon + 1]
            g_win = grip[t : t + horizon + 1]
            text = plan_codec.encode(p_win, r_win, g_win, 0, tau, rot_per_mm)
            _, kfs = plan_codec.parse(text)
            plan = plan_codec.decode(text, p_win[0], r_win[0], float(g_win[0]))
            n = min(len(plan), horizon)
            if n == 0:
                continue
            dp_mm = np.linalg.norm(plan.pos[:n] - p_win[1 : n + 1], axis=1) * 1000.0
            r_pred = Rotation.from_rotvec(plan.rotvec[:n])
            r_gt = Rotation.from_rotvec(r_win[1 : n + 1])
            dr_deg = np.linalg.norm((r_pred * r_gt.inv()).as_rotvec(), axis=1) * 180.0 / np.pi
            kf_counts.append(len(kfs))
            char_lens.append(len(text))
            pos_errs_mm.extend(dp_mm.tolist())
            rot_errs_deg.extend(dr_deg.tolist())
            if len(examples) < 3 and ep_idx == 0:
                examples.append(
                    {
                        "t": t,
                        "text": text,
                        "keyframes": len(kfs),
                        "mean_pos_err_mm": round(float(dp_mm.mean()), 2),
                        "max_pos_err_mm": round(float(dp_mm.max()), 2),
                        "mean_rot_err_deg": round(float(dr_deg.mean()), 2),
                    }
                )
    return {
        "tau_mm": tau,
        "windows": len(kf_counts),
        "keyframes_mean": round(float(np.mean(kf_counts)), 2),
        "keyframes_p90": round(float(np.percentile(kf_counts, 90)), 2),
        "chars_mean": round(float(np.mean(char_lens)), 1),
        "pos_err_mean_mm": round(float(np.mean(pos_errs_mm)), 2),
        "pos_err_p90_mm": round(float(np.percentile(pos_errs_mm, 90)), 2),
        "pos_err_max_mm": round(float(np.max(pos_errs_mm)), 2),
        "rot_err_mean_deg": round(float(np.mean(rot_errs_deg)), 2),
        "rot_err_p90_deg": round(float(np.percentile(rot_errs_deg, 90)), 2),
        "examples": examples,
    }


def render_html(report: dict) -> str:
    data_json = json.dumps(report, ensure_ascii=False)
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>RoLT Plan Codec Analysis</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 24px; background: #0f172a; color: #e2e8f0; }}
  h1, h2 {{ color: #f8fafc; }}
  .card {{ background: #1e293b; border-radius: 12px; padding: 18px 22px; margin-bottom: 18px; box-shadow: 0 4px 16px rgba(0,0,0,.25); }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 14px; }}
  th, td {{ padding: 10px 12px; border-bottom: 1px solid #334155; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ color: #94a3b8; font-weight: 600; }}
  .highlight {{ background: rgba(56, 189, 248, 0.12); }}
  code {{ background: #0f172a; padding: 3px 6px; border-radius: 6px; color: #38bdf8; font-size: 13px; }}
  .note {{ color: #94a3b8; font-size: 13px; }}
</style>
</head>
<body>
  <h1>RoLT Plan Codec 离线剖析报告</h1>
  <p class="note">数据源: <code id="src"></code> | plan_horizon = <code id="hor"></code> | rot_per_mm = <code id="rpm"></code></p>
  <div class="card">
    <h2>1. 容差 tau 扫描：压缩率 vs 重构精度上限</h2>
    <table id="tbl">
      <thead>
        <tr>
          <th>tau (mm)</th><th>窗口数</th><th>平均关键帧数</th><th>P90 关键帧</th><th>平均字符数</th>
          <th>位置误差 Mean (mm)</th><th>位置误差 P90 (mm)</th><th>位置误差 Max (mm)</th>
          <th>旋转误差 Mean (deg)</th><th>旋转误差 P90 (deg)</th>
        </tr>
      </thead>
      <tbody></tbody>
    </table>
  </div>
  <div class="card">
    <h2>2. 编码样例（默认 tau = 25.0 mm）</h2>
    <div id="examples"></div>
  </div>
<script>
const R = {data_json};
document.getElementById('src').textContent = R.source;
document.getElementById('hor').textContent = R.horizon;
document.getElementById('rpm').textContent = R.rot_per_mm;
const tbody = document.querySelector('#tbl tbody');
R.sweep.forEach(row => {{
  const tr = document.createElement('tr');
  if (Math.abs(row.tau_mm - 25.0) < 1e-6) tr.className = 'highlight';
  tr.innerHTML = `<td>${{row.tau_mm}}</td><td>${{row.windows}}</td><td>${{row.keyframes_mean}}</td>
    <td>${{row.keyframes_p90}}</td><td>${{row.chars_mean}}</td>
    <td>${{row.pos_err_mean_mm}}</td><td>${{row.pos_err_p90_mm}}</td><td>${{row.pos_err_max_mm}}</td>
    <td>${{row.rot_err_mean_deg}}</td><td>${{row.rot_err_p90_deg}}</td>`;
  tbody.appendChild(tr);
}});
const defRow = R.sweep.find(r => Math.abs(r.tau_mm - 25.0) < 1e-6) || R.sweep[0];
const exDiv = document.getElementById('examples');
(defRow.examples || []).forEach(ex => {{
  const p = document.createElement('p');
  p.innerHTML = `<b>t=${{ex.t}}</b> (keyframes=${{ex.keyframes}}, pos_err=${{ex.mean_pos_err_mm}}mm / max ${{ex.max_pos_err_mm}}mm, rot_err=${{ex.mean_rot_err_deg}}°)<br><code>${{ex.text}}</code>`;
  exDiv.appendChild(p);
}});
</script>
</body>
</html>
"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="data/libero", help="LIBERO LeRobot dataset directory")
    p.add_argument("--max_episodes", type=int, default=50, help="Max episodes to scan (0 = all)")
    p.add_argument("--stride", type=int, default=4, help="Frame stride within each episode")
    p.add_argument("--horizon", type=int, default=8)
    p.add_argument("--rot_per_mm", type=float, default=0.5)
    p.add_argument("--taus", default="5,10,15,25,40", help="Comma-separated tau values (mm)")
    p.add_argument("--out", default="outputs/analysis/codec", help="Output directory")
    args = p.parse_args()

    episodes = load_episodes(args.root, args.max_episodes)
    source = f"{args.root} ({len(episodes)} episodes)"

    taus = [float(x) for x in args.taus.split(",")]
    sweep = [evaluate_tau(episodes, tau, args.rot_per_mm, args.horizon, args.stride) for tau in taus]
    report = {"source": source, "horizon": args.horizon, "rot_per_mm": args.rot_per_mm, "sweep": sweep}

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "codec_analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "codec_analysis.html").write_text(render_html(report), encoding="utf-8")

    print(f"Saved codec analysis to {out_dir / 'codec_analysis.html'}")
    for row in sweep:
        print(
            f"tau={row['tau_mm']:4.1f}mm | kfs={row['keyframes_mean']:.2f} (p90 {row['keyframes_p90']:.1f}) | "
            f"pos_err={row['pos_err_mean_mm']:.2f}mm (p90 {row['pos_err_p90_mm']:.2f}, max {row['pos_err_max_mm']:.2f}) | "
            f"rot_err={row['rot_err_mean_deg']:.2f}deg"
        )


if __name__ == "__main__":
    main()
