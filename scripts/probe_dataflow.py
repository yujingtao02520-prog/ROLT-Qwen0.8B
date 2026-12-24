#!/usr/bin/env python3
"""Trace exactly what a RoLT training sample looks like at every node of Qwen3.5 and build an interactive HTML report.

Runs on CPU by default so it can run next to a training job that owns the GPU.

    python scripts/probe_dataflow.py --config configs/libero_0.8b_3000steps.yaml --models auto

Updates docs/rolt_all_in_one.html in place by default.

``--models auto`` = the base model + every checkpoint-*/final found in the config's output_dir.
"""

from __future__ import annotations

import argparse
import base64
import gc
import io
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from rolt.libero import plan_codec  # noqa: E402
from rolt.libero.collator import Collator  # noqa: E402
from rolt.libero.dataset import LiberoDataset  # noqa: E402
from rolt.libero.model import allowed_token_ids, load_processor  # noqa: E402
from rolt.libero.monitoring import build_token_category_map  # noqa: E402

IMAGE_PAD, VISION_START, VISION_END = 248056, 248053, 248054
STOP_IDS = [248046, 248044]
SEG_NAMES = {
    "H": "模板/特殊符", "S": "系统提示词", "U": "任务指令", "V": "图像边界", "I": "图像 token",
    "P": "Forced 前缀(不算loss)", "T": "目标(算loss)", "X": "padding",
}


# ----------------------------------------------------------------------------------------------------------- helpers
def r(x, n=4):
    """Round floats (recursively) so the JSON stays small."""
    if isinstance(x, float):
        return float(f"{x:.{n}g}") if math.isfinite(x) else None
    if isinstance(x, (list, tuple)):
        return [r(v, n) for v in x]
    if isinstance(x, dict):
        return {k: r(v, n) for k, v in x.items()}
    return x


def first_tensor(x):
    if torch.is_tensor(x):
        return x
    if isinstance(x, (list, tuple)):
        for v in x:
            t = first_tensor(v)
            if t is not None:
                return t
    if isinstance(x, dict):
        for v in x.values():
            t = first_tensor(v)
            if t is not None:
                return t
    if hasattr(x, "last_hidden_state"):
        return x.last_hidden_state
    return None


def stats(t: torch.Tensor) -> dict:
    f = t.detach().float()
    return {"shape": list(f.shape), "mean": f.mean().item(), "std": f.std().item() if f.numel() > 1 else 0.0,
            "absmax": f.abs().max().item()}


def token_norms(t: torch.Tensor) -> list[float]:
    f = t.detach().float()
    if f.dim() == 3:
        f = f[0]
    return f.norm(dim=-1).tolist()


def pca_rgb(x: torch.Tensor, k: int = 3) -> np.ndarray:
    """(N, D) -> (N, k) in [0, 255] using a joint PCA, percentile-normalised per component."""
    x = x.detach().float()
    x = x - x.mean(0, keepdim=True)
    _, _, v = torch.pca_lowrank(x, q=k + 2, center=False)
    p = (x @ v[:, :k]).numpy()
    lo, hi = np.percentile(p, 2, axis=0), np.percentile(p, 98, axis=0)
    p = np.clip((p - lo) / np.maximum(hi - lo, 1e-6), 0, 1)
    return (p * 255).astype(np.uint8)


def pca_2d(x: torch.Tensor) -> list:
    x = x.detach().float()
    x = x - x.mean(0, keepdim=True)
    _, _, v = torch.pca_lowrank(x, q=4, center=False)
    return (x @ v[:, :2]).tolist()


def patch_grid(rows: np.ndarray, n_img: int, side: int, merge: int) -> list:
    """Vision patches are stored per image in (h/m, w/m, m, m) window order -> (n_img, side, side, C) raster."""
    c = rows.shape[-1]
    out = []
    per = side * side
    for i in range(n_img):
        a = rows[i * per:(i + 1) * per].reshape(side // merge, side // merge, merge, merge, c)
        out.append(a.transpose(0, 2, 1, 3, 4).reshape(side, side, c).tolist())
    return out


def img_b64(img) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


# ------------------------------------------------------------------------------------------------------ data side
def build_dataset(cfg: dict) -> LiberoDataset:
    return LiberoDataset(
        str(REPO / cfg["root"]), history=cfg["history"], history_stride=cfg["history_stride"],
        brightness=cfg["brightness"], contrast=cfg["contrast"], saturation=cfg["saturation"], hue=cfg["hue"],
        tau=cfg["tau"], rot_per_mm=cfg["rot_per_mm"], control_hz=cfg["control_hz"], plan_horizon=cfg["plan_horizon"],
        forced_start_max=cfg.get("forced_start_max", 0), forced_start_prob=cfg.get("forced_start_prob", 0.5),
    )


def pick_indices(ds: LiberoDataset, horizon: int, seed: int) -> tuple[int, int]:
    """(normal sample with a gripper switch inside the horizon, forced-start sample in free motion)."""
    rng = random.Random(seed)
    starts = ds.dataset.episode_data_index["from"].tolist()
    eps = sorted(ds.commands)
    a = b = None
    for _ in range(4000):
        ep = rng.choice(eps)
        acts = ds.commands[ep]
        if len(acts) < 3 * horizon:
            continue
        t = rng.randint(horizon, len(acts) - horizon - 2)
        g = acts[t:t + horizon + 1, -1] > 0
        switch = bool((g[1:] != g[:-1]).any())
        if a is None and switch and not g[0]:
            a = starts[ep] + t
        elif b is None and not switch and np.abs(acts[t:t + horizon, :3]).mean() > 0.25:
            b = starts[ep] + t
        if a is not None and b is not None:
            return a, b
    raise RuntimeError("could not find probe samples")


def get_item(ds: LiberoDataset, idx: int, forced: bool, seed: int) -> dict:
    for s in range(seed, seed + 50):
        random.seed(s)
        torch.manual_seed(s)
        ds.forced_start_prob = 1.0 if forced else 0.0
        ds.forced_start_max = 3
        item = ds[idx]
        if not forced or item.get("prefix"):
            return item
    return item


def segment_tokens(tok, input_ids: list[int], labels: list[int], has_prefix: bool, attn: list[int]) -> tuple:
    im_start = tok.convert_tokens_to_ids("<|im_start|>")
    segs, imgs, texts = [], [], []
    role, img_i, header_left = None, -1, 0
    for i, tid in enumerate(input_ids):
        text = tok.decode([tid])
        texts.append(text)
        if attn[i] == 0:
            segs.append("X"); imgs.append(-1); continue
        if tid == im_start:
            header_left = 2  # <|im_start|> + role word
        if header_left > 0:
            if header_left == 1:
                role = text.strip()
            header_left -= 1
            segs.append("H"); imgs.append(-1); continue
        if labels[i] != -100:
            segs.append("T"); imgs.append(-1); continue
        if tid == VISION_START:
            img_i += 1
        if tid in (VISION_START, VISION_END):
            segs.append("V"); imgs.append(img_i); continue
        if tid == IMAGE_PAD:
            segs.append("I"); imgs.append(img_i); continue
        if role == "system":
            segs.append("S")
        elif role == "user":
            segs.append("U")
        elif role == "assistant":
            plain = text.strip()
            segs.append("P" if has_prefix and plain and "think" not in plain and tid not in STOP_IDS else "H")
        else:
            segs.append("H")
        imgs.append(-1)
    return segs, imgs, texts


def describe_sample(ds, item, idx, cfg, tok, collator) -> tuple[dict, dict]:
    raw = ds.dataset.hf_dataset[int(idx)]
    ep, t = int(raw["episode_index"]), int(raw["frame_index"])
    acts = ds.commands[ep]
    h = cfg["plan_horizon"]
    pos, rot = plan_codec.commanded_path(np.zeros(3), np.zeros(3), acts)
    win = plan_codec.relative_path(pos[t:t + h + 1], rot[t:t + h + 1])
    grip = np.where(acts[t:t + h + 1, -1] > 0, 1, -1)
    gt = plan_codec.decode(item["target"], np.zeros(3), np.zeros(3), float(grip[0]))
    _, kfs = plan_codec.parse(item["target"])
    kf_steps = list(np.cumsum([k[0] for k in kfs]).astype(int))

    batch = collator([item])
    ids = batch["input_ids"][0].tolist()
    labels = batch["labels"][0].tolist()
    attn = batch["attention_mask"][0].tolist()
    segs, imgs, texts = segment_tokens(tok, ids, labels, bool(item.get("prefix")), attn)

    lerobot_fields = {}
    full = ds.dataset[int(idx)]
    for k, v in full.items():
        if torch.is_tensor(v):
            lerobot_fields[k] = {"shape": list(v.shape), "dtype": str(v.dtype).replace("torch.", "")}
        else:
            lerobot_fields[k] = {"value": str(v)[:80]}
    hist = cfg["history"]
    stride = cfg["history_stride"]
    img_labels = [f"{'当前 t' if j == hist - 1 else f't-{(hist - 1 - j) * stride}'} · {cam}"
                  for j in range(hist) for cam in ("第三视角", "手腕相机")]
    desc = {
        "index": int(idx), "episode": ep, "frame": t, "task": item["messages"][1]["content"][-1]["text"],
        "system_prompt": item["messages"][0]["content"][0]["text"],
        "target": item["target"], "prefix": item.get("prefix") or "",
        "images": [img_b64(im) for im in item["images"]], "image_labels": img_labels,
        "image_size": list(item["images"][0].size),
        "raw_actions": acts[t:t + h].round(4).tolist(),
        "dense_mm": win[:, :3].tolist(), "dense_deg": win[:, 3:].tolist(), "dense_grip": grip.tolist(),
        "gt_plan_mm": (np.vstack([np.zeros((1, 3)), gt.pos]) * 1000).tolist(),
        "gt_plan_grip": [int(grip[0])] + gt.grip.astype(int).tolist(),
        "kf_steps": [int(s) for s in kf_steps],
        "lerobot_fields": lerobot_fields,
        "tokens": {"ids": ids, "text": texts, "seg": "".join(segs), "img": imgs},
        "batch_shapes": {k: list(v.shape) for k, v in batch.items() if torch.is_tensor(v)},
        "batch_dtypes": {k: str(v.dtype).replace("torch.", "") for k, v in batch.items() if torch.is_tensor(v)},
        "n_loss_tokens": int(sum(l != -100 for l in labels)),
    }
    return desc, batch


def micro_batch_view(ds, collator, tok, n: int, seed: int) -> dict:
    random.seed(seed)
    torch.manual_seed(seed)
    ds.forced_start_prob, ds.forced_start_max = 0.5, 3
    rng = random.Random(seed)
    items = [ds[rng.randrange(len(ds))] for _ in range(n)]
    batch = collator(items)
    rows = []
    for i, it in enumerate(items):
        segs, _, _ = segment_tokens(tok, batch["input_ids"][i].tolist(), batch["labels"][i].tolist(),
                                    bool(it.get("prefix")), batch["attention_mask"][i].tolist())
        rows.append({"seg": "".join(segs), "task": it["messages"][1]["content"][-1]["text"], "target": it["target"],
                     "prefix": it.get("prefix") or ""})
    return {"rows": rows, "shapes": {k: list(v.shape) for k, v in batch.items() if torch.is_tensor(v)}}


# ----------------------------------------------------------------------------------------------------- model side
def param_groups(model) -> dict:
    groups: dict[str, int] = {}
    per_layer = {"linear_attn": 0, "self_attn": 0, "mlp": 0}
    rules = [
        (r"visual\.(patch_embed|pos_embed)", "视觉·patch_embed+位置"),
        (r"visual\.blocks", "视觉·ViT×12"),
        (r"visual\.merger", "视觉·merger"),
        (r"embed_tokens", "词嵌入(与lm_head共享)"),
        (r"layers\.\d+\.linear_attn", "Gated DeltaNet×18"),
        (r"layers\.\d+\.self_attn", "Full Attention×6"),
        (r"layers\.\d+\.mlp", "MLP×24"),
    ]
    for name, p in model.named_parameters():
        g = next((lab for pat, lab in rules if re.search(pat, name)), "Norm/其它")
        groups[g] = groups.get(g, 0) + p.numel()
        for key in per_layer:
            if re.search(rf"layers\.0\.{key}\.|layers\.3\.{key}\.", name):
                per_layer[key] += p.numel()
    return {"groups": groups, "per_layer": per_layer, "total": sum(groups.values())}


class Tracer:
    PATTERNS = [
        r"model\.visual\.patch_embed$", r"model\.visual\.blocks\.\d+$", r"model\.visual\.merger$",
        r"model\.language_model\.embed_tokens$", r"model\.language_model\.layers\.\d+$",
        r"model\.language_model\.norm$", r"^lm_head$",
        r"model\.visual\.blocks\.0\.[a-z_0-9]+$", r"model\.language_model\.layers\.(0|3)\.[a-z_0-9]+$",
    ]

    def __init__(self, model):
        self.records, self.outputs, self.handles = [], {}, []
        self.keep = re.compile(r"(visual\.patch_embed|visual\.blocks\.(0|5|11)|visual\.merger|embed_tokens"
                               r"|language_model\.layers\.\d+|language_model\.norm)$")
        mods = dict(model.named_modules())
        for name, mod in mods.items():
            if any(re.search(p, name) for p in self.PATTERNS):
                n_params = sum(p.numel() for p in mod.parameters())
                self.handles.append(mod.register_forward_hook(self._hook(name, type(mod).__name__, n_params),
                                                              with_kwargs=True))
        first = mods["model.language_model.layers.0"]
        self.handles.append(first.register_forward_pre_hook(self._pre, with_kwargs=True))

    def _pre(self, module, args, kwargs):
        x = args[0] if args else kwargs.get("hidden_states")
        self.outputs["inputs_embeds"] = x.detach().float().clone()

    def _hook(self, name, cls, n_params):
        def fn(module, args, kwargs, out):
            x = first_tensor(args) if args else first_tensor(kwargs.get("hidden_states", kwargs))
            y = first_tensor(out)
            if y is None:
                return
            rec = {"name": name, "cls": cls, "params": n_params,
                   "in_shape": list(x.shape) if x is not None else None, **stats(y)}
            self.records.append(rec)
            if self.keep.search(name) and name != "lm_head":
                self.outputs[name] = y.detach().float().clone()
        return fn

    def close(self):
        for h in self.handles:
            h.remove()


class AllowedOnly:
    def __init__(self, allowed: list[int]):
        self.allowed = torch.tensor(allowed)

    def __call__(self, input_ids, scores):
        mask = torch.full_like(scores, float("-inf"))
        mask[:, self.allowed] = 0
        return scores + mask


@torch.no_grad()
def run_model(model, processor, desc: dict, batch: dict, item: dict, cfg: dict, cat_map: dict,
              allowed: list[int]) -> dict:
    tok = processor.tokenizer
    tracer = Tracer(model)
    t0 = time.time()
    out = model(**batch)
    fwd_s = time.time() - t0
    tracer.close()
    logits = out.logits[0].float()
    ids = batch["input_ids"][0]
    labels = batch["labels"][0]
    pos = (labels[1:] != -100).nonzero().flatten()  # logits at p predict token p+1
    gts = ids[pos + 1]
    probs = logits[pos].softmax(-1)
    ce = -probs[torch.arange(len(pos)), gts].clamp_min(1e-12).log()
    top_p, top_i = probs.topk(5, dim=-1)
    preds = []
    for j in range(len(pos)):
        gid = int(gts[j])
        preds.append({
            "pos": int(pos[j]), "gt": tok.decode([gid]), "cat": cat_map.get(gid, "other"),
            "p_gt": probs[j, gid].item(), "ce": ce[j].item(), "hit": int(top_i[j, 0]) == gid,
            "top": [[tok.decode([int(i)]), p.item()] for p, i in zip(top_p[j], top_i[j])],
        })

    outs = tracer.outputs
    mods = dict(model.named_modules())
    norm, head = mods["model.language_model.norm"], mods["lm_head"]
    layer_names = [f"model.language_model.layers.{i}" for i in range(24)]
    heat = [token_norms(outs["inputs_embeds"])] + [token_norms(outs[n]) for n in layer_names if n in outs]

    lens_p, lens_top = [], []
    for n in layer_names:
        hs = outs[n][0, pos]
        pr = head(norm(hs.to(head.weight.dtype))).float().softmax(-1)
        lens_p.append(pr[torch.arange(len(pos)), gts].tolist())
        lens_top.append([tok.decode([int(i)]) for i in pr.argmax(-1)])

    n_img = len(desc["images"])
    side = desc["image_size"][0] // model.config.vision_config.patch_size
    merge = model.config.vision_config.spatial_merge_size
    vis = {}
    for key, name in [("patch_embed", "model.visual.patch_embed"), ("block_0", "model.visual.blocks.0"),
                      ("block_5", "model.visual.blocks.5"), ("block_11", "model.visual.blocks.11")]:
        if name in outs:
            x = outs[name].reshape(-1, outs[name].shape[-1])
            vis[key] = {"rgb": patch_grid(pca_rgb(x), n_img, side, merge),
                        "norm": patch_grid(x.norm(dim=-1, keepdim=True).numpy().round(3), n_img, side, merge)}
    if "model.visual.merger" in outs:
        x = outs["model.visual.merger"].reshape(-1, outs["model.visual.merger"].shape[-1])
        s2 = side // merge
        rgb = pca_rgb(x)
        nm = x.norm(dim=-1, keepdim=True).numpy().round(3)
        vis["merger"] = {"rgb": [rgb[i * s2 * s2:(i + 1) * s2 * s2].reshape(s2, s2, 3).tolist() for i in range(n_img)],
                         "norm": [nm[i * s2 * s2:(i + 1) * s2 * s2].reshape(s2, s2, 1).tolist() for i in range(n_img)]}

    scatter = {}
    for key, name in [("embed", "inputs_embeds"), ("layer_12", "model.language_model.layers.11"),
                      ("layer_24", "model.language_model.layers.23")]:
        if name in outs:
            scatter[key] = pca_2d(outs[name][0])

    gen_text, gen_s = "", None
    try:
        msgs = [m for m in item["messages"] if m["role"] != "assistant"]
        prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False, add_vision_id=True) + desc["prefix"]
        enc = processor(text=[prompt], images=[list(item["images"])], return_tensors="pt")
        t0 = time.time()
        g = model.generate(**enc, max_new_tokens=int(cfg.get("max_new_tokens", 200)), do_sample=False,
                           logits_processor=[AllowedOnly(allowed)], eos_token_id=STOP_IDS)
        gen_s = time.time() - t0
        gen_text = desc["prefix"] + tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    except Exception as e:  # generation is a bonus; never fail the probe because of it
        gen_text = f"[generate failed: {type(e).__name__}: {e}]"
    plan = plan_codec.decode(gen_text, np.zeros(3), np.zeros(3), float(desc["dense_grip"][0]))
    gen_mm = (np.vstack([np.zeros((1, 3)), plan.pos]) * 1000).tolist() if len(plan) else []

    return {
        "loss": out.loss.item(), "acc": float(np.mean([p["hit"] for p in preds])) if preds else None,
        "forward_s": fwd_s, "generate_s": gen_s, "trace": tracer.records, "heat": heat, "predictions": preds,
        "lens": {"p_gt": lens_p, "top1": lens_top}, "vision": vis, "scatter": scatter,
        "generated": gen_text, "gen_plan_mm": gen_mm,
        "gen_plan_grip": [int(desc["dense_grip"][0])] + plan.grip.astype(int).tolist() if len(plan) else [],
        "logits_shape": list(out.logits.shape),
    }


def resolve_models(spec: str, cfg: dict) -> list[tuple[str, str]]:
    if spec != "auto":
        return [(Path(m).name if m != cfg["model_id"] else "base", m) for m in spec.split(",")]
    out = [("base (未训练)", cfg["model_id"])]
    od = REPO / cfg["output_dir"]
    ckpts = sorted(od.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    out += [(f"step {p.name.split('-')[-1]}", str(p)) for p in ckpts if (p / "config.json").exists()]
    if (od / "final" / "config.json").exists():
        out.append(("final", str(od / "final")))
    return out


def render_report(tpl: str, data: dict) -> str:
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    html, count = re.subn(r'^const DATA = .*;$', lambda _: f"const DATA = {payload};",
                          tpl, flags=re.MULTILINE)
    if count != 1:
        raise ValueError("Expected exactly one const DATA declaration in the report")
    return html


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--models", default="auto", help="'auto' or comma-separated model ids / checkpoint dirs")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="docs")
    ap.add_argument("--template", default=str(REPO / "docs" / "rolt_all_in_one.html"))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    cfg = yaml.safe_load(Path(args.config).read_text())
    out_dir = REPO / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[probe] loading processor + dataset", flush=True)
    processor = load_processor(cfg["model_id"])
    tok = processor.tokenizer
    collator = Collator(processor)
    ds = build_dataset(cfg)
    ia, ib = pick_indices(ds, cfg["plan_horizon"], args.seed)
    samples, batches, items = [], [], []
    for name, idx, forced in [("普通样本", ia, False), ("Forced-Start 样本", ib, True)]:
        item = get_item(ds, idx, forced, args.seed)
        desc, batch = describe_sample(ds, item, idx, cfg, tok, collator)
        desc["name"] = name
        samples.append(desc); batches.append(batch); items.append(item)
        print(f"[probe] {name}: idx={idx} target={desc['target']!r} prefix={desc['prefix']!r}", flush=True)
    mb = micro_batch_view(ds, collator, tok, int(cfg.get("per_device_train_batch_size", 8)), args.seed)

    cat_map = build_token_category_map(tok)
    allowed = allowed_token_ids(tok)
    model_cfg = json.loads(Path(processor.tokenizer.name_or_path, "config.json").read_text()) \
        if Path(processor.tokenizer.name_or_path, "config.json").exists() else None

    from transformers import AutoConfig, AutoModelForImageTextToText
    hf_cfg = AutoConfig.from_pretrained(cfg["model_id"]).to_dict()
    runs, params = {}, None
    for label, path in resolve_models(args.models, cfg):
        print(f"[probe] model {label}: {path}", flush=True)
        model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.float32).to(args.device).eval()
        if params is None:
            params = param_groups(model)
        runs[label] = []
        for desc, batch, item in zip(samples, batches, items):
            b = {k: (v.to(args.device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            res = run_model(model, processor, desc, b, item, cfg, cat_map, allowed)
            print(f"[probe]   {desc['name']}: loss={res['loss']:.3f} acc={res['acc']:.3f} "
                  f"fwd={res['forward_s']:.1f}s gen={res['generated']!r}", flush=True)
            runs[label].append(res)
        del model
        gc.collect()

    curves = []
    mpath = REPO / cfg["output_dir"] / "metrics_detail.jsonl"
    if mpath.exists():
        curves = [json.loads(l) for l in mpath.read_text().splitlines() if l.strip()]

    data = r({
        "meta": {"config": cfg, "config_path": args.config, "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "hf_config": {"text": hf_cfg.get("text_config"), "vision": hf_cfg.get("vision_config")},
                 "params": params, "seg_names": SEG_NAMES, "device": args.device},
        "samples": samples, "micro_batch": mb, "runs": runs, "curves": curves,
    })
    tpl = Path(args.template).read_text(encoding="utf-8")
    report = out_dir / "rolt_all_in_one.html"
    temp = report.with_suffix(".html.tmp")
    try:
        temp.write_text(render_report(tpl, data), encoding="utf-8", newline="\n")
        temp.replace(report)
    finally:
        temp.unlink(missing_ok=True)
    print(f"[probe] wrote {report}", flush=True)


if __name__ == "__main__":
    main()
