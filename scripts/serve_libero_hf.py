#!/usr/bin/env python3
"""Pure-PyTorch HuggingFace plan server speaking the exact RoLT Unix-socket IPC protocol.

Drop-in alternative to ``scripts/serve_libero.py`` (vLLM) that runs directly inside ``envs/train``
with pruned LM-head logits masking (only ~20 allowed tokens) and Qwen3.5 FLA acceleration.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from rolt.libero import plan_codec  # noqa: E402
from rolt.libero.ipc import recv_msg, send_msg  # noqa: E402
from rolt.libero.model import allowed_token_ids, load_model, load_processor  # noqa: E402
from transformers import LogitsProcessor, LogitsProcessorList  # noqa: E402

READY = "[rolt] server ready"


class AllowedTokensMask(LogitsProcessor):
    def __init__(self, allowed_ids: list[int], vocab_size: int, device: torch.device) -> None:
        mask = torch.full((vocab_size,), float("-inf"), device=device)
        mask[torch.tensor(allowed_ids, dtype=torch.long, device=device)] = 0.0
        self.mask = mask

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        return scores + self.mask[: scores.shape[-1]]


class HFEngine:
    def __init__(self, model_dir: str) -> None:
        stats = json.loads((Path(model_dir) / "dataset_stats.json").read_text(encoding="utf-8"))
        plan = stats["plan"]
        self.max_new_tokens = int(plan.get("max_new_tokens", 64))
        self.system_prompt = plan_codec.system_prompt(plan["control_hz"], int(plan["horizon"]))
        self.model = load_model(model_dir).to("cuda").eval()
        self.processor = load_processor(model_dir)
        allowed = allowed_token_ids(self.processor.tokenizer)
        vocab_size = self.model.get_output_embeddings().weight.shape[0]
        self.logits_processor = LogitsProcessorList([AllowedTokensMask(allowed, vocab_size, torch.device("cuda"))])
        print(f"[rolt-hf] loaded {model_dir}, allowed_tokens={len(allowed)}", file=sys.stderr, flush=True)

    def _prompt(self, instruction: str, n_images: int) -> str:
        messages = [
            {"role": "system", "content": [{"type": "text", "text": self.system_prompt}]},
            {"role": "user", "content": [{"type": "image"}] * n_images + [{"type": "text", "text": instruction}]},
        ]
        return self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False, add_vision_id=True
        )

    @staticmethod
    def _images(header: dict, blobs: list[bytes]) -> list[Image.Image]:
        return [Image.frombytes("RGB", (w, h), b) for (h, w), b in zip(header["shapes"], blobs)]

    @torch.inference_mode()
    def generate(self, header: dict, blobs: list[bytes]) -> dict:
        t0 = time.perf_counter()
        imgs = self._images(header, blobs)
        prefix = header.get("prefix") or ""
        prompt = self._prompt(header["instruction"], len(imgs)) + prefix
        inputs = self.processor(text=[prompt], images=[imgs], return_tensors="pt").to("cuda")
        out_ids = self.model.generate(
            **inputs,
            max_new_tokens=min(64, self.max_new_tokens),
            do_sample=False,
            logits_processor=self.logits_processor,
        )
        new_ids = out_ids[0, inputs["input_ids"].shape[1] :]
        gen_text = self.processor.tokenizer.decode(new_ids, skip_special_tokens=True)
        elapsed = time.perf_counter() - t0
        return {
            "text": gen_text,
            "seconds": round(elapsed, 4),
            "first_keyframe_s": round(elapsed, 4),
            "tokens": int(new_ids.numel()),
            "marks": [[round(elapsed, 4), len(gen_text)]],
            "finish": "stop",
        }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--socket", required=True)
    p.add_argument("--gpu_mem", type=float, default=0.35)
    args = p.parse_args()

    engine = HFEngine(args.model)
    if os.path.exists(args.socket):
        os.unlink(args.socket)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(args.socket)
    srv.listen(4)
    print(READY, flush=True)
    try:
        while True:
            conn, _ = srv.accept()
            with conn:
                while True:
                    try:
                        header, blobs = recv_msg(conn)
                    except (EOFError, ConnectionError):
                        break
                    op = header.get("op", "generate")
                    if op == "shutdown":
                        send_msg(conn, {"ok": True})
                        return
                    if op == "prefetch":
                        send_msg(conn, {"ok": True})
                        continue
                    send_msg(conn, engine.generate(header, blobs))
    finally:
        srv.close()
        if os.path.exists(args.socket):
            os.unlink(args.socket)


if __name__ == "__main__":
    main()
