<h1 align="center">RoLT · Qwen3.5-0.8B on LIBERO</h1>

<p align="center">
  <a href="README.en.md">English</a> · <a href="README.md">简体中文</a> · <a href="validation/README.md">Validation report</a> · <a href="validation/episodes.csv">Episode data</a> · <a href="https://arxiv.org/abs/2612.30082">Paper</a>
</p>

<p align="center">
  <img src="docs/media/rollouts.gif" width="960" alt="Three successful LIBERO simulations showing the robot loading a microwave, placing a moka pot on a stove and sorting two mugs">
</p>

<p align="center"><sub>Selected successes from step 2,000 · LIBERO-Long · initial state 0 · 2× playback</sub></p>

**Two checkpoints solved 390 of 400 trials (97.5%) on a single RTX 5090.** At step 3,000 the robot completed four more long-horizon trials than at step 2,000, but lost two spatial and two goal trials. The two policies disagreed on 14 initial states.

This independent reproduction of [RoLT by Cai et al.](https://github.com/facebookresearch/RoLT/tree/d1e69f532764aaa372182d382e853433179c7203) trains Qwen3.5-0.8B to generate action plans as text from two camera views and a language instruction. The [upstream license](LICENSE) applies.

## Six checkpoints on matched trials

![Success rose from 23.75% at step 500 to 97.5% at both steps 2,000 and 3,000](docs/media/results.png)

We ran 40 tasks with the first 10 initial states per task, for 2,400 rollouts across six checkpoints. Each checkpoint covers 400 of the 2,000 standard episodes. Evaluation used three-step lookahead with real-time timing disabled.

- [Validation report and reproduction commands](validation/README.md) · [Download the interactive report](https://raw.githubusercontent.com/yujingtao02520-prog/ROLT-Qwen0.8B/main/validation/LIBERO-validation.html) and open it locally.
- [Per-episode data](validation/episodes.csv) · [Weight checksums](validation/SHA256SUMS)

Verify all six scores from the repository root with Python alone.

~~~bash
python validation/verify.py
~~~

## Earlier experiments and guides

The archived videos and charts below cover the original 16-episode pilot. The matched comparison above uses a separate evaluation run.

Clone the repository or extract the full ZIP archive, then open the HTML files in a browser. Keep the numbered directories beside `outputs/stages/index.html` so the videos play. The interactive reports are in Chinese.

- [Training curves, results by suite, and 32 video replays](outputs/stages/index.html)
- [Interactive overview with an RDP segmentation slider and real examples](docs/rolt_all_in_one.html)
- [Illustrated guide to RoLT](docs/rolt_interactive_guide.html)
- [Model data flow](outputs/analysis/dataflow/rolt_dataflow.html)
- [Trajectory compression and reconstruction error](outputs/analysis/codec_libero/codec_analysis.html)
- [Raw training metrics](outputs/stages/metrics_detail.jsonl)

## Running the project

On Linux, use the files in `requirements/` to set up separate environments for training (`envs/train`) and simulation (`envs/libero`). Training started with Python 3.10 and PyTorch 2.11 with CUDA 12.8. The last 500 updates used PyTorch 2.14.1 with CUDA 13.0. Install [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) in the simulation environment. The first training run needs access to Hugging Face to download Qwen3.5-0.8B and `physical-intelligence/libero`.

Run these commands from the repository root. To regenerate the report from archived metrics alone, run just the second command.

~~~bash
bash scripts/train_libero_0.8b_5090.sh 3000
python scripts/stage_report.py
~~~

The report generator reads local training logs when available and falls back to archived metrics. The evaluation script `scripts/stage_run.sh` skips checkpoints with existing evaluation summaries and resumes training if a required checkpoint is missing. Use a clean output directory for independent experiments to keep new results separate from the archive.
