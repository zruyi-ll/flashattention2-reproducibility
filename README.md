# FlashAttention-2 可复现案例作业包

这份作业复现 FlashAttention-2，并用 CUDA Graph 补充运行时调度优化。实验流程包括基准对照、正确性检查、性能与显存测量、Profiler 分析和完整文本模型验证。

## 下载与运行

先完整解压 ZIP。普通电脑双击根目录的 **`双击复算结果.html`**。页面在浏览器里用原始计时样本复算主要数字，可切换序列长度、核对七轮计时，并打开相应记录或研究报告。此入口离线运行，只需支持 JavaScript 的浏览器。

要在自己的显卡上重新测量，用 Linux x86_64、一张空闲的 Ampere/Ada 显卡（建议 24 GB）、支持 CUDA 12.1 的 NVIDIA 驱动，以及带 venv/pip 的 Python 3.10。在解压目录运行：

```bash
bash run_gpu.sh
```

首次会联网安装固定版本的依赖到包内的 .venv，随后运行全部测量和分析。在终端末尾的 COMPLETE 行可找到本机结果。如需先测试安装，执行 `bash run_gpu.sh check`。默认使用物理 GPU 0，换卡可执行 `GPU_INDEX=2 bash run_gpu.sh`。已有匹配环境时，可设置 `FA2_PYTHON` 为该环境的 Python 绝对路径跳过安装。每次测量在 runs/ 下建立独立目录。

[阅读研究报告](report/研究报告.md) · [下载完整项目](https://github.com/zruyi-ll/flashattention2-reproducibility/archive/refs/heads/main.zip)

## 项目结果

- RTX 4090 上，BF16 因果注意力、序列长度 8192 时，FA2 相对 SDPA math 的前向加反向加速 6.14 倍，allocated 峰值显存降低 96.2%。
- Tiny Shakespeare 上的四层字符级 Transformer，在序列长度 2048 时训练步加速 2.46 倍。
- CUDA Graph 在短序列注意力前向中达到 2.38 倍加速，并记录捕获成本和摊平复用次数。
- 算子输出、梯度和完整模型数值检查通过。实验程序、环境版本、原始记录、分析图表和校验清单均随包提供。

## 文件目录

| 目录 | 内容 |
| --- | --- |
| `report/` | PDF 研究报告、可编辑 Markdown |
| `code/` | 注意力基准、完整模型、Profiler、分析和启动脚本 |
| `data/` | Tiny Shakespeare 文本及来源信息 |
| `raw/micro/` | 三轮算子测试的配置、逐轮结果和数值检查 |
| `raw/language_model/` | 完整模型的计时、输出与梯度对照、训练记录 |
| `raw/profiler/` | CUDA trace、算子表和执行摘要 |
| `raw/` | GPU 状态、软件环境、安装清单 |
| `analysis/` | 汇总 CSV、JSON 与结果图 |

## 在 Linux NVIDIA GPU 主机逐步运行

请在解压目录（能看到 README.md 和 code/）打开终端。前置条件为 Linux x86_64、一张空闲的 NVIDIA Ampere 或 Ada GPU、支持 CUDA 12.1 的驱动和 Python 3.10。建议准备 24GB 显存。正式结果来自 RTX 4090。首次安装需要能访问 PyTorch、PyPI 和 GitHub Releases。FA2 预编译 wheel 的直链见 `code/requirements.txt`，实测版本及 SHA256 见 `raw/installation_manifest.json`。独立环境安装命令如下：

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r code/requirements.txt
```

先运行小规模检查，再运行 BF16 和 FP16 矩阵：

```bash
python code/benchmark_fa2.py --stage smoke --include-cuda-graph --warmup 10 --repeats 30 --trials 7 --output runs/smoke-bfloat16
python code/benchmark_fa2.py --stage matrix --dtype bfloat16 --include-cuda-graph --warmup 10 --repeats 30 --trials 7 --output runs/matrix-bfloat16
python code/benchmark_fa2.py --stage matrix --dtype float16 --include-cuda-graph --warmup 10 --repeats 30 --trials 7 --output runs/matrix-float16
```

随后运行完整文本模型和 Profiler：

```bash
python code/benchmark_language_model.py --data data/input.txt --output runs/language_model --trials 7 --repeats 20 --steps 120
python code/profile_attention.py --output runs/profiler
```

程序会在每个结果目录保存环境、参数、运行时间、显存、数值检查和日志。原始实验结果位于 `raw/`，表格与图像位于 `analysis/`，可用来对照重新运行的结果。

在同一目录执行以下两行，把刚测出的三个算子结果目录写入清单，再生成汇总表和图：

```bash
python -c "import json; from pathlib import Path; p=Path('runs'); names=['smoke-bfloat16','matrix-bfloat16','matrix-float16']; (p/'micro_runs.json').write_text(json.dumps([str((p/n).resolve()) for n in names]))"
python code/analyze_formal.py --runs runs/micro_runs.json --lm runs/language_model --output runs/analysis
```

## 用随包数据复算报告数字

如果想先核对报告，在解压目录执行下面两行即可从原始样本重新生成汇总表和六张图。此步骤使用 CPU、Python 和 Matplotlib（原实验 3.7.0），可在 Windows PowerShell 或 Linux 终端执行。输出在新目录 `recheck/analysis/`。

```bash
python -c "import json; from pathlib import Path; p=Path('recheck'); p.mkdir(exist_ok=True); raw=Path('raw/micro'); dirs=sorted(raw.glob('smoke-*'))+sorted(raw.glob('matrix-bfloat16-*'))+sorted(raw.glob('matrix-float16-*')); (p/'micro_runs.json').write_text(json.dumps([str(d.resolve()) for d in dirs]))"
python code/analyze_formal.py --runs recheck/micro_runs.json --lm raw/language_model --output recheck/analysis
```

## 测量口径

算子计时包含统一的输出布局转换，Q/K/V 构造与 CPU-GPU 传输在计时之外。性能矩阵每组配置预热 10 次，每轮计时 30 次，重复 7 轮。加速比根据同步墙钟时间的中位数计算。完整训练步包含投影、MLP、loss、反向、梯度裁剪与 AdamW 更新。

`allocated` 表示 PyTorch 张量分配器的峰值用量，`reserved` 表示分配器保留量。Profiler 数据用于查看内核组织，性能结论来自独立计时。主注意力矩阵固定每批 token 数为 8192，短序列矩阵固定 batch=2。

## 参考资料

- FlashAttention 论文 <https://arxiv.org/abs/2205.14135>
- FlashAttention-2 论文 <https://arxiv.org/abs/2307.08691>
- 固定版本的开源代码 <https://github.com/Dao-AILab/flash-attention/tree/v2.7.4.post1>
- PyTorch 2.2 与 FlashAttention-v2 <https://pytorch.org/blog/pytorch2-2/>
- PyTorch CUDA Graphs <https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/>
- Tiny Shakespeare 数据源 <https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare>

上游许可证见 `raw/UPSTREAM_LICENSE`。本项目结果来自随包脚本与实验数据。

## AI 辅助说明

开发和整理阶段使用 Codex 辅助编写与调试脚本、整理数据、修订报告和制作学习 PPT。测量和分析运行随包 Python/Bash 代码，无需配置 AI 服务、API 密钥或形式化求解器。完整模型负载使用本地 PyTorch 训练四层字符级 Transformer，输入文本在 `data/input.txt`，模型配置和训练参数见 `code/benchmark_language_model.py` 与 `raw/language_model/arguments.json`。

公开版本将原始记录中的机器路径和 GPU 唯一标识匿名化。各轮计时、显存与数值检查结果保留原值。
