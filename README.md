# RoLT · Qwen3.5-0.8B on LIBERO

**简体中文** · [English](README.en.md)

单张 RTX 5090 上的机器人动作文本训练与闭环仿真。基于 [facebookresearch/RoLT](https://github.com/facebookresearch/RoLT/tree/d1e69f532764aaa372182d382e853433179c7203) 的 LIBERO 代码，增加单卡训练监控、HF 推理、录像与交互报告。沿用 [上游许可证](LICENSE)。

## 训练与评测快照

主线计划训练 3000 步，全局批次 384（8 × 48），每 500 步保存权重。首次运行在 2112 步中断，从 2000 步的权重恢复，优化器动量重置。归档指标含中断前记录，报告按续训分支绘图。尚无最终模型，仓库不含数据集和权重。

| 主线检查点 | 成功 / 总数 | 成功率 |
|---:|---:|---:|
| 500 | 1 / 16 | 6.25% |
| 1000 | 13 / 16 | 81.25% |
| 1500 | 16 / 16 | 100% |
| 2000 | 16 / 16 | 100% |

每次固定抽取四个套件各前两个任务、各前两个初态，提前规划 3 步，非实时执行。结果仅代表这 16 局。初版 300 步结果仅作为报告对照，未计入主线。每个任务保留初态 0 的录像。

## 离线报告

下载整个仓库并解压，在浏览器中打开 HTML。阶段报告需保留旁边的数字目录以播放视频。

- [训练曲线、分套件结果和 32 段回放](outputs/stages/index.html)
- [全景交互报告，含 RDP 分段滑块与真实样本](docs/rolt_all_in_one.html)
- [交互式原理图解](docs/rolt_interactive_guide.html)
- [模型数据流](outputs/analysis/dataflow/rolt_dataflow.html)
- [轨迹压缩误差分析](outputs/analysis/codec_libero/codec_analysis.html)
- [原始训练指标](outputs/stages/metrics_detail.jsonl)

## 运行

Linux 下按 requirements 分离训练与 LIBERO 仿真环境，放在 envs/train 和 envs/libero。训练使用 Python 3.10、CUDA 12.8 版 PyTorch 2.11。仿真环境还需安装 [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)。首次训练需要访问 Hugging Face 下载 Qwen3.5-0.8B 和 physical-intelligence/libero。

~~~bash
bash scripts/train_libero_0.8b_5090.sh 3000
python scripts/stage_report.py
~~~

报告生成器优先读取本机训练日志，缺失时使用归档指标。scripts/stage_run.sh 会跳过已有评测摘要，发现缺少检查点时会触发续训。独立复现实验请另用干净的输出目录，避免混用归档结果。
