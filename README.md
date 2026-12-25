<h1 align="center">RoLT · Qwen3.5-0.8B on LIBERO</h1>

<p align="center">
  <a href="https://huggingface.co/jingtaoyu/rolt-0.8b"><img src="docs/media/huggingface.svg" height="26" alt="Hugging Face · rolt-0.8b"></a>
</p>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a> · <a href="validation/README.md">Validation report</a> · <a href="validation/episodes.csv">Episode data</a>
</p>

<p align="center">
  I tried training the LIBERO branch of <a href="https://github.com/facebookresearch/RoLT">RoLT</a> (Qwen3.5-0.8B) on a single RTX 5090, and the results were genuinely surprising — both the 2,000-step and 3,000-step checkpoints solved <strong>390 / 400 trials (97.5%)</strong> across all four LIBERO suites.
</p>

<p align="center">
  <img src="docs/media/rollouts.gif" width="800" height="390" alt="Three LIBERO simulations using the 2K checkpoint at 2× speed">
  <br><sub>Step 2,000 · Three selected successes · 2× playback</sub>
</p>

<p align="center">
  <a href="validation/README.md"><img src="docs/media/libero-400.png" width="800" height="457" alt="Steps 2,000 and 3,000 each solved 390/400 trials (97.5%)"></a>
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
<summary>Training and reproduction</summary>

On Linux, use the files in `requirements/` to set up separate environments for training (`envs/train`) and simulation (`envs/libero`). Training started with Python 3.10 and PyTorch 2.11 with CUDA 12.8. The last 500 updates used PyTorch 2.14.1 with CUDA 13.0. Install [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) in the simulation environment. The first training run needs access to Hugging Face to download `Qwen/Qwen3.5-0.8B` and `physical-intelligence/libero`.

Run this command from the repository root:

~~~bash
bash scripts/train_libero_0.8b_5090.sh 3000
~~~

See [validation/README.md](validation/README.md) for the full 400-episode evaluation commands.

</details>

<p align="center"><sub>Independent reproduction of <a href="https://github.com/facebookresearch/RoLT">facebookresearch/RoLT</a> · <a href="LICENSE">License</a></sub></p>
