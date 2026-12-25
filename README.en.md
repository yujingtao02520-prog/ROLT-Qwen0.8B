<h1 align="center">RoLT · Qwen3.5-0.8B on LIBERO</h1>

<p align="center">
  <a href="https://huggingface.co/jingtaoyu/rolt-0.8b"><img src="docs/media/huggingface.svg" height="26" alt="Hugging Face · rolt-0.8b"></a>
</p>

<p align="center">
  <a href="README.en.md">English</a> · <a href="README.md">简体中文</a> · <a href="validation/README.md">Validation report</a> · <a href="validation/episodes.csv">Episode data</a>
</p>

<p align="center">
  <img src="docs/media/rollouts.gif" width="960" alt="Three LIBERO simulations using the 2K checkpoint at 2× speed">
  <br><sub>Step 2,000 · Three selected successes · 2× playback</sub>
</p>

<p align="center">
  <a href="validation/README.md"><img src="docs/media/libero-400.png" width="960" alt="Steps 2,000 and 3,000 each solved 390/400 trials (97.5%)"></a>
  <br><sub>Same 40 tasks × 10 initial states per checkpoint, simulated without real-time delays.</sub>
</p>

<details>
<summary>Verify scores and reproduce the evaluation</summary>

**Steps 2,000 and 3,000 each solved 390/400 trials (97.5%)**

[Validation report](validation/README.md) · [Interactive report](validation/LIBERO-validation.html) · [Weight checksums](validation/SHA256SUMS)

~~~bash
python validation/verify.py
~~~

</details>

<details>
<summary>Pilot runs, training and guides</summary>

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

</details>

<p align="center"><sub>Independent reproduction of <a href="https://github.com/facebookresearch/RoLT">facebookresearch/RoLT</a> · <a href="LICENSE">License</a></sub></p>
