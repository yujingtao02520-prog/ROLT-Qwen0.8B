# LIBERO validation report

[Project](../README.en.md) · [Interactive report](LIBERO-validation.html) (download and open offline) · [Episode data](episodes.csv) · [Score verifier](verify.py) · [Checkpoint hashes](SHA256SUMS)

**The 2,000-step and 3,000-step policies both solved 390 of 400 trials.** The later policy completed four more long-horizon trials, two fewer spatial trials and two fewer goal trials. Object scores remained perfect. Which checkpoint you choose depends on the tasks you care about.

## Results

Each suite column counts successes out of 100. We evaluated every checkpoint on the same 40 tasks and the same ten initial states per task.

| Training step | Spatial | Object | Goal | Long | Solved | Success |
|---:|---:|---:|---:|---:|---:|---:|
| 500 | 24 | 37 | 33 | 1 | 95 | 23.75% |
| 1,000 | 81 | 93 | 66 | 59 | 299 | 74.75% |
| 1,500 | 100 | 100 | 94 | 90 | 384 | 96.00% |
| **2,000** | **100** | **100** | **98** | 92 | **390** | **97.50%** |
| 2,500 | 98 | 99 | 96 | 95 | 388 | 97.00% |
| **3,000** | 98 | **100** | 96 | **96** | **390** | **97.50%** |

### Which trials changed?

The policies agreed on 386 outcomes. Both succeeded on 383 and both failed on three. Seven trials switched in each direction. The table lists all 14 changes, grouped by task. Numbers are zero-based initial state IDs.

| Task | Only 2K solved | Only 3K solved |
|---|---|---|
| Bowl on the ramekin → plate | 9 | — |
| Bowl on the stove → plate | 7 | — |
| Open the top drawer and place the bowl inside | 8 | — |
| Wine bottle → rack | 4, 7 | 3 |
| Bowl → bottom drawer, then close it | — | 2 |
| Two mugs → separate plates | — | 2, 5 |
| Mug → plate and pudding → right of plate | 9 | — |
| Alphabet soup and cream cheese → basket | — | 0, 9 |
| Both moka pots → stove | 4 | 9 |

The 2,500-step model solved two fewer trials than the 2,000-step model. This small difference alone cannot establish overfitting. The 16-episode pilot in the [older report](../outputs/stages/index.html) reused some of these initial states and is excluded from the counts.

## Check the numbers locally

Run this from the repository root with Python 3.10 or later. It requires no GPU, weights or third-party packages.

~~~bash
python validation/verify.py
~~~

The verifier rejects duplicate or missing trials, unmatched checkpoint sets, invalid outcomes and out-of-range motion counts. It recomputes the table and the paired 2K/3K counts from [2,400 episode records](episodes.csv). This checks internal consistency. Reproducing the physical simulation requires the separate procedure below.

## Evaluation protocol

- **Policy** — Qwen3.5-0.8B fine-tuned with [RoLT](https://arxiv.org/abs/2612.30082) on [Physical Intelligence's LIBERO conversion](https://huggingface.co/datasets/physical-intelligence/libero). External and wrist RGB cameras at 256 × 256, sampled at the current step and four control steps earlier.
- **Actions** — Greedy text generation with a restricted token set and a 64-token cap. Eight-step plans at 20 Hz with a three-step committed prefix when planning ahead. The simulator waits for inference.
- **Sampling** — LIBERO-Spatial, Object, Goal and LIBERO-10 (Long), all ten tasks per suite, indices 0–9 of the 50 predefined initial states. Environment seed 7. One rollout per checkpoint and initial state.
- **Scoring** — After ten settling steps, the simulator reports completion within 220, 280, 300 or 520 motion steps, respectively. The CSV records the training step, suite, task, initial state, binary success and motion count. Each episode has equal weight.
- **Scope** — These 400 trials are a fixed subset of the 2,000 standard episodes. They informed checkpoint selection. The scores do not establish real-time performance, generalization to unseen tasks or readiness for physical deployment.

## Run the simulation

Use Linux with CUDA and EGL. Install [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and the [simulation dependencies](../requirements/libero.txt) into `envs/libero`. Add ImageIO and imageio-ffmpeg for MP4 output. Install the policy dependencies in `envs/train`. See the [simulation](sim-env.txt) and [inference](policy-env.txt) version snapshots for the original runs. These list selected packages and may require platform-specific PyTorch wheels.

Place the two model folders under `weights/` with their processors, tokenizer files and `dataset_stats.json`. The [weight manifest](SHA256SUMS) identifies the exact files. GitHub contains no model binaries.

~~~bash
(cd weights && sha256sum -c ../validation/SHA256SUMS)
for step in 2000 3000; do
  MUJOCO_GL=egl envs/libero/bin/python scripts/eval400.py \
    --model "weights/checkpoint-$step" \
    --server_python envs/train/bin/python \
    --server_script scripts/serve_libero_hf.py \
    --plan_ahead 3 --plan_ahead_prefix \
    --tasks_per_suite 0 --episodes_per_task 10 \
    --out "outputs/validation/$step"
done
~~~

Use a separate output directory for each experiment. The evaluator reuses completed rows from `episodes.jsonl` when resuming. It writes a progress page, per-task videos for initial state 0, and a final `summary_video.json`. The archive includes the original per-episode outcomes. Independent reruns may vary with physics and GPU libraries.

## Training history

One RTX 5090, BF16, eight examples per microbatch and 48 accumulation passes per optimizer update. The [configuration](../configs/libero_0.8b_3000steps.yaml) specifies a peak learning rate of 1.225e-4, cosine decay and 300 warmup steps. The run resumed from weights at steps 2,000 and 2,500 after interruptions. Optimizer momentum reset each time. The last 500 updates used PyTorch 2.14.1+cu130 and Triton 3.8.0 with saves every 100 steps. Earlier updates used PyTorch 2.11.0+cu128 and Triton 3.6.0. All six checkpoints used the same inference environment for scoring.
