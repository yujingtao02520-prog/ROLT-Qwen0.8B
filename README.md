<h1 align="center">RoLT · Qwen3.5-0.8B on LIBERO</h1>

<p align="center">
  <a href="https://huggingface.co/jingtaoyu/rolt-0.8b"><img src="docs/media/huggingface.svg" height="26" alt="Hugging Face · rolt-0.8b"></a>
</p>

<p align="center">
  <a href="README.en.md">English</a> · <a href="README.md">简体中文</a> · <a href="validation/README.md">Validation report</a> · <a href="validation/episodes.csv">Episode data</a>
</p>

<p align="center">
  <img src="docs/media/rollouts.gif" width="960" alt="Three LIBERO simulations using the 2K checkpoint at 2× speed">
  <br><sub>2000 步模型 · 三段成功回放 · 2 倍速</sub>
</p>

<p align="center">
  <a href="validation/README.md"><img src="docs/media/libero-400.png" width="960" alt="2000 步和 3000 步模型均成功 390/400 局（97.5%）"></a>
  <br><sub>每个模型使用相同的 40 个任务 × 10 个初态，非实时仿真。</sub>
</p>

<details>
<summary>验证成绩与复现</summary>

**2000 步和 3000 步模型均成功 390/400 局（97.5%）**

[Validation report](validation/README.md) · [英文交互报告](validation/LIBERO-validation.html) · [模型校验值](validation/SHA256SUMS)

~~~bash
python validation/verify.py
~~~

</details>

<details>
<summary>早期实验、训练与图解</summary>

下方阶段报告归档了早期 16 局抽测，和上方每模型 400 局的对照实验分开统计。

下载整个仓库并解压，在浏览器中打开 HTML。阶段报告需保留旁边的数字目录以播放视频。

- [训练曲线、分套件结果和 32 段回放](outputs/stages/index.html)
- [全景交互报告，含 RDP 分段滑块与真实样本](docs/rolt_all_in_one.html)
- [交互式原理图解](docs/rolt_interactive_guide.html)
- [模型数据流](outputs/analysis/dataflow/rolt_dataflow.html)
- [轨迹压缩误差分析](outputs/analysis/codec_libero/codec_analysis.html)
- [原始训练指标](outputs/stages/metrics_detail.jsonl)

## 运行

Linux 下按 requirements 分离训练与 LIBERO 仿真环境，放在 envs/train 和 envs/libero。训练初期使用 Python 3.10、PyTorch 2.11 和 CUDA 12.8，最后 500 步升级到 PyTorch 2.14.1 和 CUDA 13.0。仿真环境还需安装 [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)。首次训练需要访问 Hugging Face 下载 Qwen3.5-0.8B 和 physical-intelligence/libero。

~~~bash
bash scripts/train_libero_0.8b_5090.sh 3000
python scripts/stage_report.py
~~~

报告生成器优先读取本机训练日志，缺失时使用归档指标。scripts/stage_run.sh 会跳过已有评测摘要，发现缺少检查点时会触发续训。独立复现实验请另用干净的输出目录，避免混用归档结果。

</details>

<p align="center"><sub>独立复现 <a href="https://github.com/facebookresearch/RoLT">facebookresearch/RoLT</a> · <a href="LICENSE">许可证</a></sub></p>
