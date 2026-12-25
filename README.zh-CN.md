<h1 align="center">RoLT · Qwen3.5-0.8B on LIBERO</h1>

<p align="center">
  <a href="https://huggingface.co/jingtaoyu/rolt-0.8b"><img src="docs/media/huggingface.svg" height="26" alt="Hugging Face · rolt-0.8b"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong> · <a href="validation/README.md">验证报告</a> · <a href="validation/episodes.csv">逐局数据</a>
</p>

<p align="center">
  我试着用单张 RTX 5090 复现训练了 <a href="https://github.com/facebookresearch/RoLT">RoLT</a> 的 LIBERO 分支（Qwen3.5-0.8B），结果令人惊讶——2000 步和 3000 步模型在全部四个 LIBERO 套件上均达到了 <strong>390 / 400 局（97.5%）</strong> 的闭环成功率。
</p>

<p align="center">
  <img src="docs/media/rollouts.gif" width="800" height="390" alt="2000 步模型在 LIBERO 上的三段成功回放（2 倍速）">
  <br><sub>2000 步模型 · 三段成功回放 · 2 倍速</sub>
</p>

<p align="center">
  <a href="validation/README.md"><img src="docs/media/libero-400.png" width="800" height="457" alt="2000 步和 3000 步模型均成功 390/400 局（97.5%）"></a>
  <br><sub>每个模型使用相同的 40 个任务 × 10 个初态，非实时仿真。</sub>
</p>

<details>
<summary>验证成绩与复现</summary>

**2000 步和 3000 步模型均成功 390/400 局（97.5%）**

[验证报告](validation/README.md) · [英文交互报告](validation/LIBERO-validation.html) · [模型校验值](validation/SHA256SUMS)

~~~bash
python validation/verify.py
~~~

</details>

<details>
<summary>训练与复现</summary>

Linux 下按 `requirements/` 分离训练与 LIBERO 仿真环境，放在 `envs/train` 和 `envs/libero`。训练初期使用 Python 3.10、PyTorch 2.11 和 CUDA 12.8，最后 500 步升级到 PyTorch 2.14.1 和 CUDA 13.0。仿真环境还需安装 [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)。首次训练需要访问 Hugging Face 下载 `Qwen/Qwen3.5-0.8B` 和 `physical-intelligence/libero`。

~~~bash
bash scripts/train_libero_0.8b_5090.sh 3000
~~~

400 局对照评测的完整复现命令见 [validation/README.md](validation/README.md)。

</details>

<p align="center"><sub>独立复现 <a href="https://github.com/facebookresearch/RoLT">facebookresearch/RoLT</a> · <a href="LICENSE">许可证</a></sub></p>
