#!/usr/bin/env python3
"""Closed-loop LIBERO rollout evaluator with side-by-side video recording (agentview + wrist + plan text HUD).

Supports both the official vLLM server (scripts/serve_libero.py) and a pure-PyTorch HF server fallback
(scripts/serve_libero_hf.py) over the exact same Unix socket IPC protocol.

Usage:
    python scripts/eval_libero_video.py \
        --model outputs/libero_0.8b_3000steps/final \
        --server_python envs/serve/bin/python \
        --server_script scripts/serve_libero.py \
        --suites libero_spatial,libero_object,libero_goal,libero_10 \
        --tasks_per_suite 2 --episodes_per_task 2 \
        --plan_ahead 3 --plan_ahead_prefix \
        --out outputs/eval_video/current
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from rolt.libero import plan_codec  # noqa: E402
from rolt.libero.evaluator import (  # noqa: E402
    CONTROL_HZ,
    Episode,
    FRAME_SKIP,
    MAX_STEPS,
    make_env,
    obs_images,
    suite_tasks,
)
from rolt.libero.ipc import PlanClient  # noqa: E402


class RecordingEpisode(Episode):
    """Episode subclass that captures upright agentview + wrist frames and the latest predicted plan text."""

    def __init__(self, *args, record_video: bool = True, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.record_video = record_video
        self.frames: list[np.ndarray] = []
        self.last_plan_text: str = ""
        self.plan_history: list[dict] = []

    def _request(self, ahead: bool = False) -> None:
        images = obs_images([*self._history_obs(), self.obs])
        prefix = self._forced_start_text() if ahead and self.forced_start else ""
        committed = min(self.plan_ahead, self._remaining()) if ahead else 0
        text = self.client.plan(images, self.instruction, prefix)
        self.last_plan_text = text
        self.plan_history.append({"step": self.motion_steps, "ahead": ahead, "prefix": prefix, "text": text})
        if self.set_p is None:
            from rolt.libero.evaluator import controller_eef_pose

            self.set_p, self.set_r = controller_eef_pose(self.env)
        plan = plan_codec.decode(text, self.set_p, self.set_r, self.grip)
        holds = {}
        if self.realtime:
            sched = plan_codec.hold_schedule(
                text, len(prefix), self.client.last_marks, committed, len(plan), 1.0 / CONTROL_HZ
            )
            holds = {committed + i: h for i, h in enumerate(sched) if h}
        if ahead:
            self.pending, self.pending_age, self.pending_holds = plan, 0, holds
        else:
            self.plan, self.k, self.since, self.holds = plan, 0, 0, holds

    def _capture(self, step_idx: int, status: str = "") -> None:
        if not self.record_video or self.obs is None:
            return
        agent, wrist = obs_images([self.obs])
        w, h = agent.size
        canvas = Image.new("RGB", (w * 2, h + 56), (15, 23, 42))
        canvas.paste(agent, (0, 0))
        canvas.paste(wrist, (w, 0))
        draw = ImageDraw.Draw(canvas)
        grip_str = "CLOSE" if self.grip > 0 else "OPEN"
        line1 = f"step={step_idx:03d} | grip={grip_str} | {self.instruction[:54]}"
        line2 = f"plan: {self.last_plan_text[:68]}" + (f"  [{status}]" if status else "")
        draw.text((8, h + 8), line1, fill=(226, 232, 240))
        draw.text((8, h + 30), line2, fill=(56, 189, 248) if not status else ((74, 222, 128) if status == "SUCCESS" else (248, 113, 113)))
        self.frames.append(np.asarray(canvas, dtype=np.uint8))

    def run(self, init_state, max_steps: int) -> bool:
        self.env.reset()
        self.obs = self.env.set_init_state(init_state)
        t = 0
        while t < max_steps + FRAME_SKIP:
            if t < FRAME_SKIP:
                self._remember()
                self.obs, _, _, _ = self.env.step([0.0] * 6 + [self.grip])
                t += 1
                continue
            if self.pending is not None and self._needs_plan():
                self._switch_to_pending()
            if self._needs_plan():
                self._request()
            if self.plan_ahead and self.pending is None and self.plan is not None and self._remaining() <= self.plan_ahead:
                self._request(ahead=True)
            hold = self._hold_now()
            self._remember()
            self.obs, _, done, _ = self.env.step([0.0] * 6 + [self.grip] if hold else self._next_action())
            if hold:
                if self.motion_steps:
                    self.hold_steps += 1
                else:
                    self.startup_hold_steps += 1
                self.env.env.timestep -= 1
                self.env.env.done = False
                if done:
                    self._capture(self.motion_steps, "SUCCESS")
                    return True
                continue
            t += 1
            self.motion_steps += 1
            self.since += 1
            if self.pending is not None:
                self.pending_age += 1
            if self.motion_steps % 2 == 0 or done:
                self._capture(self.motion_steps, "SUCCESS" if done else "")
            if done:
                return True
            self._maybe_prefetch()
        self._capture(self.motion_steps, "TIMEOUT")
        return False


def save_video(frames: list[np.ndarray], path: Path, fps: int = 10) -> None:
    if not frames:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # Try imageio mp4 first, then fall back to animated GIF via PIL (always available!)
    try:
        import imageio.v2 as imageio

        imageio.mimsave(str(path), frames, fps=fps)
    except Exception:
        gif_path = path.with_suffix(".gif")
        imgs = [Image.fromarray(f) for f in frames]
        imgs[0].save(gif_path, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0)


def start_server(args: argparse.Namespace, sock: str, log_path: Path) -> subprocess.Popen:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    cmd = [
        args.server_python,
        str(REPO / args.server_script),
        "--model",
        args.model,
        "--socket",
        sock,
        "--gpu_mem",
        str(args.gpu_mem),
    ]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.time() + 240
    while True:
        if log_path.exists() and "[rolt] server ready" in log_path.read_text(errors="ignore"):
            return proc
        if proc.poll() is not None:
            tail = log_path.read_text(errors="ignore")[-2000:] if log_path.exists() else ""
            raise RuntimeError(f"Server exited ({proc.returncode}):\n{tail}")
        if time.time() > deadline:
            proc.terminate()
            raise TimeoutError(f"Server startup timed out; see {log_path}")
        time.sleep(2)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--server_python", required=True)
    p.add_argument("--server_script", default="scripts/serve_libero.py")
    p.add_argument("--suites", default="libero_spatial,libero_object,libero_goal,libero_10")
    p.add_argument("--tasks_per_suite", type=int, default=2, help="First N tasks per suite (0 = all 10)")
    p.add_argument("--episodes_per_task", type=int, default=2, help="First N initial states per task")
    p.add_argument("--plan_ahead", type=int, default=3)
    p.add_argument("--plan_ahead_prefix", action="store_true")
    p.add_argument("--realtime", action="store_true")
    p.add_argument("--gpu_mem", type=float, default=0.35)
    p.add_argument("--out", default="outputs/eval_video/current")
    args = p.parse_args()

    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = json.loads((Path(args.model) / "dataset_stats.json").read_text())
    sock = f"/tmp/rolt_video_{os.getpid()}.sock"
    server = start_server(args, sock, out_dir / "server.log")

    summary = {"model": args.model, "suites": {}, "episodes": []}
    try:
        client = PlanClient(sock)
        for suite in args.suites.split(","):
            tasks = suite_tasks(suite)
            if args.tasks_per_suite > 0:
                tasks = tasks[: args.tasks_per_suite]
            s_ok, s_tot = 0, 0
            for task in tasks:
                np.random.seed(7)
                env, init_states, instruction = make_env(suite, task)
                n_ep = min(args.episodes_per_task, len(init_states))
                for ep_i in range(n_ep):
                    ep = RecordingEpisode(
                        env,
                        client,
                        stats,
                        instruction,
                        args.plan_ahead,
                        args.plan_ahead_prefix,
                        args.realtime,
                        record_video=(ep_i == 0),  # record first episode of every task
                    )
                    ok = ep.run(init_states[ep_i], MAX_STEPS[suite])
                    s_ok += int(ok)
                    s_tot += 1
                    vid_rel = None
                    if ep.frames:
                        vid_path = out_dir / "videos" / f"{suite}__{task}__ep{ep_i}_{'OK' if ok else 'FAIL'}.mp4"
                        save_video(ep.frames, vid_path, fps=10)
                        vid_rel = str(vid_path.name if vid_path.exists() else vid_path.with_suffix(".gif").name)
                    rec = {
                        "suite": suite,
                        "task": task,
                        "episode": ep_i,
                        "instruction": instruction,
                        "success": bool(ok),
                        "motion_steps": ep.motion_steps,
                        "hold_steps": ep.hold_steps,
                        "video": vid_rel,
                        "sample_plans": ep.plan_history[:4],
                    }
                    summary["episodes"].append(rec)
                    print(
                        f"[{suite}] {task} ep{ep_i}: {'SUCCESS' if ok else 'FAIL'} "
                        f"(steps={ep.motion_steps}, video={vid_rel})",
                        flush=True,
                    )
                env.close()
            summary["suites"][suite] = {
                "success": s_ok,
                "total": s_tot,
                "success_rate": round(s_ok / max(1, s_tot), 4),
            }
        tot_ok = sum(v["success"] for v in summary["suites"].values())
        tot_n = sum(v["total"] for v in summary["suites"].values())
        summary["overall"] = {"success": tot_ok, "total": tot_n, "success_rate": round(tot_ok / max(1, tot_n), 4)}
        summary["timings_count"] = len(client.timings)
        if client.timings:
            secs = sorted(t["seconds"] for t in client.timings)
            summary["latency_median_ms"] = round(1000 * secs[len(secs) // 2], 1)
        (out_dir / "summary_video.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\n=== OVERALL ===", json.dumps(summary["overall"]), "median_ms:", summary.get("latency_median_ms"))
        client.shutdown()
    finally:
        server.terminate()
        server.wait()


if __name__ == "__main__":
    main()
