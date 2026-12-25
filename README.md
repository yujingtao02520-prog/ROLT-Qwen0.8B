<h1 align="center">RoLT · Qwen3.5-0.8B on LIBERO</h1>

<p align="center">
  <a href="README.en.md">English</a> · <a href="README.md">简体中文</a> · <a href="validation/README.md">Validation report</a> · <a href="validation/episodes.csv">Episode data</a> · <a href="https://arxiv.org/abs/2612.30082">Paper</a>
</p>

<p align="center">
  <img src="docs/media/rollouts.gif" width="960" alt="Three successful LIBERO simulations showing the robot loading a microwave, placing a moka pot on a stove and sorting two mugs">
</p>

<p align="center"><sub>2000 步模型的三个成功案例 · LIBERO-Long · 初态 0 · 两倍速回放</sub></p>

**单张 RTX 5090 训练，2000 步和 3000 步模型均完成 390/400 局（97.5%）。** 两版有 14 局结果不同。3000 步模型在长程任务中多成功 4 局，空间和目标任务各少成功 2 局。

本项目独立复现 [Cai 等人的 RoLT](https://github.com/facebookresearch/RoLT/tree/d1e69f532764aaa372182d382e853433179c7203)，用双视角图像和语言指令预测机械臂动作文本。训练共 3000 步，按[上游许可](LICENSE)分享代码。

## 六个阶段，同一组初态

![单卡训练的六个阶段，成功率从 23.75% 提高到 97.5%](docs/media/results.png)

六个检查点各跑 40 个任务，每个任务使用前 10 个初态，合计 2400 局。每个检查点覆盖标准 2000 局中的 400 局，采用提前 3 步规划的非实时仿真。结果仅代表该子集。

- [英文验证报告与复现命令](validation/README.md) · [下载英文交互报告](https://raw.githubusercontent.com/yujingtao02520-prog/ROLT-Qwen0.8B/main/validation/LIBERO-validation.html)（保存后用浏览器打开）
- [逐局数据](validation/episodes.csv) · [模型文件校验值](validation/SHA256SUMS)

在仓库根目录执行以下命令即可核对成绩，无需显卡或模型权重。

~~~bash
python validation/verify.py
~~~

## 早期实验与原理图解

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
