# RoLT · Qwen3.5-0.8B on LIBERO

[简体中文](README.md) · **English**

This project trains Qwen3.5-0.8B to predict robot actions as text on a single RTX 5090 and evaluates the resulting policy in closed-loop LIBERO simulations. It extends the LIBERO code from [facebookresearch/RoLT](https://github.com/facebookresearch/RoLT/tree/d1e69f532764aaa372182d382e853433179c7203) with training diagnostics, Hugging Face inference, video recording, and interactive reports. The [upstream license](LICENSE) applies.

## Training and evaluation snapshot

The main run targets 3,000 optimizer steps with a global batch of 384 samples (8 per microbatch × 48 accumulation steps). The trainer saves weights every 500 steps. Training stopped at step 2,112 and resumed from the weights at step 2,000 with optimizer momentum reset. The archived metrics include the interrupted run. The charts follow the resumed run after step 2,000.

This snapshot predates the final model. The repository excludes datasets and model weights.

| Checkpoint (step) | Successful episodes / total | Success rate |
|---:|---:|---:|
| 500 | 1 / 16 | 6.25% |
| 1000 | 13 / 16 | 81.25% |
| 1500 | 16 / 16 | 100% |
| 2000 | 16 / 16 | 100% |

**These results cover 16 fixed episodes per checkpoint.** Each evaluation uses the first two tasks in each of four suites and the first two initial states per task. The policy plans three steps ahead with real-time timing disabled. The report shows the separate 300-step baseline for comparison. Videos cover initial state 0 for each task.

## Offline reports

Clone the repository or extract the full ZIP archive, then open the HTML files in a browser. Keep the numbered directories beside `outputs/stages/index.html` so the videos play. The interactive reports are in Chinese.

- [Training curves, results by suite, and 32 video replays](outputs/stages/index.html)
- [Interactive overview with an RDP segmentation slider and real examples](docs/rolt_all_in_one.html)
- [Illustrated guide to RoLT](docs/rolt_interactive_guide.html)
- [Model data flow](outputs/analysis/dataflow/rolt_dataflow.html)
- [Trajectory compression and reconstruction error](outputs/analysis/codec_libero/codec_analysis.html)
- [Raw training metrics](outputs/stages/metrics_detail.jsonl)

## Running the project

On Linux, use the files in `requirements/` to set up separate environments for training (`envs/train`) and simulation (`envs/libero`). The training run used Python 3.10 and PyTorch 2.11 with CUDA 12.8. Install [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) in the simulation environment. The first training run needs access to Hugging Face to download Qwen3.5-0.8B and `physical-intelligence/libero`.

Run these commands from the repository root. To regenerate the report from archived metrics alone, run just the second command.

~~~bash
bash scripts/train_libero_0.8b_5090.sh 3000
python scripts/stage_report.py
~~~

The report generator reads local training logs when available and falls back to archived metrics. The evaluation script `scripts/stage_run.sh` skips checkpoints with existing evaluation summaries and resumes training if a required checkpoint is missing. Use a clean output directory for independent experiments to keep new results separate from the archive.
