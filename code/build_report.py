"""Build the Chinese course report from verified, downloaded experiment data."""
import argparse
import json
from pathlib import Path
import re
import html
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--package",type=Path,required=True)
    args=p.parse_args()
    root=args.package
    data=json.loads((root/"analysis/summary.json").read_text(encoding="utf-8"))
    profile=json.loads((root/"raw/profiler/summary.json").read_text(encoding="utf-8"))
    env=data["environments"][0]
    manifest=json.loads((root/"raw/installation_manifest.json").read_text(encoding="utf-8"))
    output=root/"report";output.mkdir(exist_ok=True)
    pdfmetrics.registerFont(TTFont("Song",r"C:\Windows\Fonts\simsun.ttc",subfontIndex=0))
    pdfmetrics.registerFont(TTFont("Hei",r"C:\Windows\Fonts\simhei.ttf"))
    pdfmetrics.registerFontFamily("Song",normal="Song",bold="Hei",italic="Song",boldItalic="Hei")
    styles={
        "title":ParagraphStyle("title",fontName="Hei",fontSize=20,leading=29,spaceAfter=14,textColor=colors.HexColor("#173345")),
        "subtitle":ParagraphStyle("subtitle",fontName="Song",fontSize=10.5,leading=17,spaceAfter=13,textColor=colors.HexColor("#44515b")),
        "h1":ParagraphStyle("h1",fontName="Hei",fontSize=15,leading=22,spaceBefore=7,spaceAfter=10,textColor=colors.HexColor("#173345")),
        "h2":ParagraphStyle("h2",fontName="Hei",fontSize=11.5,leading=18,spaceBefore=8,spaceAfter=5),
        "body":ParagraphStyle("body",fontName="Song",fontSize=10.5,leading=17,spaceAfter=8),
        "small":ParagraphStyle("small",fontName="Song",fontSize=8.8,leading=14,spaceAfter=6,textColor=colors.HexColor("#424c54")),
        "cell":ParagraphStyle("cell",fontName="Song",fontSize=9,leading=13),
        "caption":ParagraphStyle("caption",fontName="Song",fontSize=9,leading=14,spaceAfter=9,textColor=colors.HexColor("#44515b")),
        "code":ParagraphStyle("code",fontName="Courier",fontSize=8,leading=12,spaceAfter=7),
    }
    for style in styles.values():
        style.wordWrap="CJK"
    story=[];md=[]
    def text(value,kind="body"):
        story.append(Paragraph(value,styles[kind]))
        editable=re.sub(r'<link href="([^"]+)"[^>]*>(.*?)</link>',r'[\2](\1)',value)
        editable=html.unescape(editable.replace("<br/>","\n").replace("<b>","**").replace("</b>","**").replace("<super>","^(").replace("</super>",")"))
        md.append(("# " if kind=="title" else "## " if kind=="h1" else "### " if kind=="h2" else "")+editable+"\n")
    def heading(value):text(value,"h1")
    def table(headers,rows,widths=None):
        content=[[Paragraph("<b>"+escape(str(v))+"</b>",styles["cell"]) for v in headers]]
        content += [[Paragraph(escape(str(v)),styles["cell"]) for v in row] for row in rows]
        t=Table(content,colWidths=widths,repeatRows=1,hAlign="LEFT")
        t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#edf1f3")),("GRID",(0,0),(-1,-1),.35,colors.HexColor("#c7cfd4")),("VALIGN",(0,0),(-1,-1),"TOP"),("LEFTPADDING",(0,0),(-1,-1),7),("RIGHTPADDING",(0,0),(-1,-1),7),("TOPPADDING",(0,0),(-1,-1),6),("BOTTOMPADDING",(0,0),(-1,-1),6)]))
        story.append(t);story.append(Spacer(1,8))
        md.append("| "+" | ".join(headers)+" |\n|"+"---|"*len(headers)+"\n"+"\n".join("| "+" | ".join(str(v) for v in row)+" |" for row in rows)+"\n")
    def figure(name,caption,width=170*mm):
        from PIL import Image as PILImage
        f=root/"analysis"/name
        with PILImage.open(f) as im:w,h=im.size
        story.append(Image(str(f),width=width,height=width*h/w));text(caption,"caption")
        md.append(f"![{caption}](../analysis/{name})\n")
    def page():story.append(PageBreak());md.append("\n---\n")
    def comparison(length,causal=1,dtype="bfloat16"):
        return next(r for r in data["comparisons"] if r["length"]==length and r["causal"]==causal and r["dtype"]==dtype)
    def model(length,mode):return next(r for r in data["model_comparisons"] if r["length"]==length and r["mode"]==mode)
    main_result=comparison(8192)
    lm_result=model(2048,"train_step")
    smoke=[r for r in data["graphs"] if r["scope"]=="smoke" and r["backend"]=="flash_attn_2"]
    max_graph=max(smoke,key=lambda r:r["speedup"])
    min_graph=min(smoke,key=lambda r:r["speedup"])

    text("FlashAttention-2 系统优化复现","title")
    text("GPU 显存访问、并行执行与 CUDA Graph 调度<br/>实验日期：2026 年 12 月 4 日　修订日期：2026 年 12 月 7 日","subtitle")
    heading("摘要")
    text("本文围绕 Transformer 注意力的显存开销和执行效率，在 RTX 4090 24GB 上复现 FlashAttention-2（FA2），并结合 CUDA Graph 优化任务提交。实验对比显式注意力、PyTorch SDPA 数学后端、自动后端和官方 FA2，分析计算耗时、峰值显存及数值误差，再通过 Tiny Shakespeare 文本上的小型 Transformer 检验完整模型的性能。")
    text(f"在 BF16、因果注意力、序列长度 8192、每批总 token 数 8192 时，FA2 相对 SDPA math 的前向加反向加速达到 <b>{main_result['speedup_math_to_fa2']:.2f} 倍</b>，峰值已分配显存降低 <b>{main_result['memory_reduction_percent']:.1f}%</b>。完整语言模型在长度 2048 时的训练步加速为 <b>{lm_result['speedup']:.2f} 倍</b>。")
    text(f"CUDA Graph 在短序列前向中进一步减少了提交开销，长度 128 时加速 {max_graph['speedup']:.2f} 倍；长度 2048 时，普通调用与图重放耗时接近。自动 SDPA 与官方 FA2 的性能也较为接近，Profiler 显示自动后端已采用 FlashAttention 路径。")
    table(["项目","优化层一","优化层二"],[
        ["优化对象","注意力分块、HBM/SRAM 数据复用、GPU 工作划分","CPU 到 GPU 的任务提交、静态图重放"],
        ["实现","官方 FA2 v2.7.4.post1","PyTorch CUDA Graph"],
        ["主要度量","前向/反向耗时、峰值显存、正确性","前向耗时、捕获成本、复用次数"],
        ["验证负载","标准 Q/K/V 注意力","同一算子及完整 Transformer 前向"],
    ],[62*mm,54*mm,54*mm])
    text("关键词：系统优化；FlashAttention-2；显存；CUDA Graph；性能复现。","small")
    text("工作内容：复现官方 FA2，建立四组实现对照，分析算子和调度两层优化，并在真实文本任务上验证性能与数值结果。","small")

    page();heading("1　优化对象与技术机制")
    text("标准缩放点积注意力定义为：")
    text("Attention(Q, K, V) = softmax(QK<super>T</super> / √d + mask)V","body")
    text("其中 B 为 batch 大小，H 为注意力头数，L 为序列长度，d 为每个头的维度。显式实现先生成 B×H×L×L 的得分矩阵，再计算 softmax 概率并乘以 V。中间结果占用显存，并产生多次全局内存读写。以 BF16 为例，单个得分矩阵约占 2BHL² 字节，softmax 的 FP32 中间量和反向保存量还会增加存储开销。")
    text("FlashAttention 使用分块和在线 softmax，在片上存储中处理局部块，并在反向阶段重计算所需信息，从而省去完整注意力矩阵的显存存储。[1] 其数学定义与标准注意力一致，算术复杂度为 O(L²)，优化集中于中间结果存储和数据搬运。分块改变了浮点运算顺序，输出和梯度误差通过 FP32 参考进行检查。")
    text("FlashAttention-2 在此基础上减少非矩阵乘运算，沿序列维度增加线程块并行，并调整线程束间的工作划分，减少共享内存通信。[2] 这些设计共同提高 GPU 执行效率，后文通过耗时、显存和执行轨迹分析其效果。")
    table(["实现","中间矩阵与执行路径","比较目的"],[
        ["显式 eager","QK、mask、FP32 softmax、PV 分步执行","直观、可检查的传统实现"],
        ["SDPA math","强制关闭 flash 与 memory-efficient 后端","较强的数学实现参照"],
        ["SDPA auto","由 PyTorch 选择；Profiler核对实际路径","比较框架自动优化的效果"],
        ["独立 FA2","官方 flash_attn_func","复现开源项目的公开实现"],
    ],[31*mm,89*mm,50*mm])
    text("CUDA Graph 将固定形状、固定地址的 GPU 计算捕获为图，通过重放减少 Python、框架和驱动的重复提交成本。[4] 它与 FA2 的算子优化形成互补：FA2改善计算和访存，CUDA Graph压缩提交过程。图重放实验采用注意力及完整模型的前向计算。")

    page();heading("2　环境、基线与实验协议")
    table(["项目","本次配置"],[
        ["GPU",env["gpu"]+"，物理 GPU 7，24GB 级显存"],
        ["运行环境","Linux，Python 3.10.12，PyTorch "+env["torch"]],
        ["CUDA 与 FA2",str(env["torch_cuda"])+" 运行时；flash-attn "+str(env["flash_attn"])],
        ["上游版本","v2.7.4.post1，commit 5231d95fe13733fb534c01895f7ea88c6a6c7793"],
        ["数值配置","FP16/BF16；dropout=0；TF32 关闭；固定随机种子"],
        ["主要矩阵","L=512/1024/2048/4096/8192，B=8192/L，H=16，d=128"],
        ["短负载矩阵","L=128/512/2048，B=2，H=8，d=64，BF16 因果注意力"],
        ["统计方法","预热10次；每轮30次调用；7轮，取中位数；配置顺序随机化"],
    ],[36*mm,134*mm])
    text("每个配置使用独立进程，使分配器状态与张量生命周期相互隔离。输入、输出统一为连续的 B×L×H×d 布局，SDPA 的输出布局转换计入耗时。输入在计时前生成并驻留 GPU；算子实验测量注意力计算，完整模型实验计入投影、MLP、损失、反向和优化器更新。")
    text("计时同时使用 CUDA event 和同步墙钟，加速比按墙钟中位数计算。event 记录 GPU 流上的时间区间，包含执行及等待提交的空隙。每项配置测量 7 轮，原始值保存在 samples.jsonl；预热、图捕获、首次重放和稳定态分别记录。")
    text("显存采用 PyTorch 分配器口径：allocated 为张量分配峰值，reserved 为分配器保留峰值。访存机制结合显存分配记录和 Profiler 轨迹分析。主矩阵固定 B×L=8192，随长度增加相应减小 batch；短负载矩阵固定 batch=2，用于观察较小计算下的提交开销。")
    text(f"共完成 {data['micro_total']} 项算子性能配置，全部成功。正确性测试覆盖 FP16/BF16、长度127/256/1024、头维度64/128以及因果和非因果掩码。测试环境、版本、官方 wheel 地址和 SHA256 均随代码提供。","small")
    text("原论文以 A100 等硬件分析 FA2 相对 FA1 的改进；本文在 RTX 4090 上比较数学实现、自动 SDPA 和官方 FA2，考察其显存与执行性能。","small")

    page();heading("3　注意力计算性能对比")
    figure("time_bfloat16.png","图1　BF16注意力前向加反向。每批总token数固定为8192，纵轴为对数。")
    table(["L","math/ms","FA2/ms","math/FA2","auto/FA2"],[
        [str(l),f"{comparison(l)['math_ms']:.3f}",f"{comparison(l)['fa2_ms']:.3f}",f"{comparison(l)['speedup_math_to_fa2']:.2f}×",f"{comparison(l)['speedup_auto_to_fa2']:.2f}×"] for l in [512,1024,2048,4096,8192]
    ],[23*mm,35*mm,35*mm,40*mm,37*mm])
    text("表1　BF16、因果注意力、前向加反向的同步墙钟中位数。auto/FA2 大于1表示独立FA2较快，小于1表示自动SDPA较快。","caption")
    text("因果注意力中，序列长度从 512 增至 8192 时，FA2 相对数学后端的加速由 4.61 倍增至 6.14 倍。随着得分矩阵增大，中间结果存储和搬运的开销上升，FA2 的优势更加明显。非因果结果见图1左侧，其完整注意区域带来更高的计算量。")
    text("自动 SDPA 与官方 FA2 的耗时接近，表1中的时间比为 0.99～1.03。Profiler 显示自动后端采用 flash 路径，与 PyTorch 2.2 集成 FlashAttention-v2 的实现一致。[3] 两者都已具备高效注意力能力，官方库的额外性能差异主要体现在具体配置上。")
    text(f"FP16曲线与逐轮记录见 analysis 和 raw 目录。全部算子配置的7轮墙钟时间变异系数最大为 {data['max_wall_cv']*100:.2f}%。","small")

    page();heading("4　显存结果与执行轨迹")
    figure("memory_bfloat16.png","图2　BF16因果注意力的峰值allocated显存，每批总token数固定为8192。")
    table(["L","math/MiB","FA2/MiB","allocated降低"],[
        [str(l),f"{comparison(l)['math_mib']:.1f}",f"{comparison(l)['fa2_mib']:.1f}",f"{comparison(l)['memory_reduction_percent']:.1f}%"] for l in [512,1024,2048,4096,8192]
    ],[25*mm,48*mm,48*mm,49*mm])
    text("每批总token数固定时，传统注意力的中间矩阵量 BHL² 随 L 增长，FA2 的输入和输出规模则保持稳定。表中数学后端的峰值显存从 784.2MiB 增至 8464.2MiB，FA2 维持在约 321MiB，显存降幅由 59.1% 增至 96.2%。这一差异体现了分块计算对中间存储的节省。")
    table(["后端","5次前向的kernel事件数","累计kernel时间/微秒"],[
        [r["backend"],str(r["kernel_events"]),f"{r['kernel_us_sum']:.1f}"] for r in profile
    ],[55*mm,62*mm,53*mm])
    text("表2　B=2、L=2048、H=8、d=64时的Profiler轨迹。表内时间来自带Profiler的执行过程，用于分析内核组织；性能对比采用表1的独立计时。","caption")
    text("5次前向中，显式实现启动了65个内核，数学后端启动了75个，自动SDPA和FA2各启动5个。高效实现将多个步骤组织到融合内核中，减少中间结果分配与内核提交。")

    page();heading("5　CUDA Graph：调度收益与成本")
    figure("cuda_graph.png","图3　同一FA2算子的普通提交与CUDA Graph前向重放。左右两图的batch与头维度不同。")
    table(["短负载 L","普通/微秒","Graph/微秒","时间比","捕获/ms"],[
        [str(r['length']),f"{r['regular_ms']*1000:.2f}",f"{r['graph_ms']*1000:.2f}",f"{r['speedup']:.2f}×",f"{r['capture_ms']:.2f}"] for r in smoke
    ],[25*mm,36*mm,36*mm,36*mm,37*mm])
    text("长度128和512时，CUDA Graph分别将前向耗时由28.60微秒降至12.03微秒、由33.30微秒降至20.47微秒。此时GPU计算较短，提交开销占比较高。长度2048时，图重放耗时127.97微秒，与普通调用的125.51微秒接近，计算本身逐渐成为主要开销。")
    text("图捕获需要一次性准备，并持有固定的输入输出地址和私有内存池。设普通调用耗时为 t、重放耗时为 g、捕获成本为 C，在 t&gt;g 时，摊平捕获成本所需的复用次数约为 C/(t-g)。这一关系可用于选择适合长期重复执行的配置。")
    text(f"长度128的捕获时间为 {max_graph['capture_ms']:.2f}ms，约需 {max_graph['break_even_replays']:.0f} 次复用摊平成本；reserved峰值由 {max_graph['regular_reserved_mib']:.1f}MiB增至 {max_graph['graph_reserved_mib']:.1f}MiB。加速效果和常驻显存共同决定了图重放的使用成本。","small")
    text("图捕获采用固定形状的前向计算。每次捕获后替换输入内容，再将重放输出与普通调用比较，检查图是否正确处理新数据。完整模型前向的图重放结果见下一节。")

    page();heading("6　真实文本上的完整模型验证")
    text("完整模型实验采用 Tiny Shakespeare 文本，共1,115,394字节，按文本顺序划分为90%训练集和10%验证集。[5] 字符级因果Transformer包含4层、隐藏维度512、8个注意力头和维度2048的FFN，共13,717,504个参数，dropout=0。通过替换注意力实现，比较其在真实文本任务中的计算性能。")
    figure("language_model.png","图4　完整模型前向与训练步。训练步包含损失、反向、梯度裁剪及AdamW更新。")
    table(["L","任务","math/ms","FA2/ms","加速比"],[
        [str(r['length']),"前向" if r['mode']=="inference" else "训练步",f"{r['math_ms']:.2f}",f"{r['fa2_ms']:.2f}",f"{r['speedup']:.2f}×"] for r in data['model_comparisons']
    ],[22*mm,31*mm,39*mm,39*mm,39*mm])
    text("各后端从相同随机种子初始化，使用相同的文本批次计划。计时从GPU驻留输入开始，训练性能测试重复处理同形状批次；线性层和注意力使用BF16 autocast，参数与优化器状态保持FP32。")
    text(f"长度2048、batch=4时，完整训练步由29.61ms降至12.05ms，输入token处理吞吐由 {lm_result['math_tokens_per_second']:,.0f} 提升至 {lm_result['fa2_tokens_per_second']:,.0f} 个/秒。","small")
    text("算子与完整模型的结果呈现出清楚的层次差异：注意力加速后，投影、MLP、归一化和优化器等环节占比上升，完整训练步获得2.46倍加速。端到端测量因此更能反映实际训练效率。","small")

    page();heading("7　数值正确性与训练结果")
    text(f"独立FA2在本次正确性集合中的最大输出相对RMSE为 {data['fa2_max_output_relative_rmse']:.6f}，最大梯度相对RMSE为 {data['fa2_max_gradient_relative_rmse']:.6f}。所有正确性集合通过后才开始相应性能测试。判据、绝对误差和输出/dQ/dK/dV逐项结果均保存在correctness.json。")
    text("正确性测试采用关闭TF32的FP32参考。判据为相对RMSE≤2倍dtype机器epsilon、按参考最大值归一化的最大误差≤4倍epsilon；优化后端还需满足最大绝对误差≤2倍eager误差加容差。该测试集合同时检查输出和dQ/dK/dV，逐项误差与容差记录在correctness.json中。")
    table(["完整模型后端","logits相对RMSE","梯度相对L2","loss绝对差"],[
        [r['backend'],f"{r['logit_relative_rmse']:.5f}",f"{r['gradient_relative_l2']:.5f}",f"{r['loss_abs_error']:.5f}"] for r in data['model_validation']
    ],[47*mm,43*mm,43*mm,37*mm])
    figure("learning.png","图5　相同初始化和文本窗口下训练120步的验证集交叉熵。",155*mm)
    learning_math=next(r for r in data['learning'] if r['backend']=='sdpa_math')
    learning_fa=next(r for r in data['learning'] if r['backend']=='flash_attn_2')
    text(f"两条验证损失曲线基本重合。训练120步后，math与FA2的验证交叉熵分别为 {learning_math['curve'][-1]['validation_loss']:.4f} 和 {learning_fa['curve'][-1]['validation_loss']:.4f}，表明更换注意力实现后，短程训练的学习表现保持一致。","small")
    text("后续可在A100等硬件上扩展测试，结合Nsight采集带宽和占用率计数器，进一步分析内核性能，并增加较大模型的长程训练验证。")

    page();heading("8　结论与复现说明")
    text("FA2通过改进注意力的存储和执行方式，显著降低长序列的显存需求，并提高相对数学后端的计算效率。PyTorch自动SDPA已采用高效注意力，性能与官方库接近。CUDA Graph则主要改善短计算的重复提交效率，复用次数和常驻内存是选择配置时的重要因素。算子、完整模型和执行轨迹三个层面的测量，共同解释了性能提升的来源。")
    text("提交包按report、code、raw、analysis和data组织，分别保存报告、代码、原始记录、汇总图表及文本数据。依赖与安装清单记录FA2版本、wheel地址与SHA256，每张图表均可追溯到原始测量值。")
    text("下载仓库并解压后，双击根目录的 HTML 文件即可用原始计时复算主要结果。在配有 Ampere 或 Ada 显卡的 Linux 主机上，按 README 准备驱动及 Python 3.10，在仓库根目录执行 bash run_gpu.sh 即可重新测量，输出保存在 runs 目录。")
    text("复现流程依次为：安装官方包、正确性检查、BF16/FP16性能矩阵、完整模型、Profiler和结果分析。脚本采用固定种子，每次创建新的结果目录，保留数值验证、逐轮计时和环境信息，便于复查。")
    heading("参考文献")
    refs=[
        ("[1] Dao, Tri, et al. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. NeurIPS, 2022.","https://arxiv.org/abs/2205.14135"),
        ("[2] Dao, Tri. FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning. ICLR, 2024.","https://arxiv.org/abs/2307.08691"),
        ("[3] PyTorch. PyTorch 2.2: FlashAttention-v2 integration, AOTInductor. 2024.","https://pytorch.org/blog/pytorch2-2/"),
        ("[4] PyTorch. Accelerating PyTorch with CUDA Graphs. 2021.","https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/"),
        ("[5] Karpathy, Andrej. char-rnn, Tiny Shakespeare dataset.","https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare"),
        ("[6] Dao-AILab. FlashAttention official implementation, release v2.7.4.post1.","https://github.com/Dao-AILab/flash-attention/tree/v2.7.4.post1"),
    ]
    for label,url in refs:
        text(escape(label)+f' <link href="{url}" color="#214f73">链接</link>',"small")
    text("实验及资料访问日期：2026-12-04。代码编写和文稿整理使用AI辅助，实验结果与数据来源均随提交包提供。","small")

    def decorate(canvas,doc):
        canvas.saveState();w,h=A4
        canvas.setStrokeColor(colors.HexColor("#c7cfd4"));canvas.setLineWidth(.4);canvas.line(20*mm,h-17*mm,w-20*mm,h-17*mm)
        canvas.setFont("Song",8);canvas.setFillColor(colors.HexColor("#56616a"));canvas.drawString(20*mm,h-13*mm,"系统优化课程项目　FlashAttention-2复现")
        canvas.drawString(20*mm,12*mm,"实测日期 2026-12-04")
        canvas.drawRightString(w-20*mm,12*mm,str(doc.page));canvas.restoreState()
    path=output/"FlashAttention2系统优化复现报告_修订版.pdf"
    doc=SimpleDocTemplate(str(path),pagesize=A4,leftMargin=20*mm,rightMargin=20*mm,topMargin=23*mm,bottomMargin=20*mm,
        title="FlashAttention-2系统优化复现",author="课程项目",subject="算子、显存与执行调度的实测复现")
    doc.build(story,onFirstPage=decorate,onLaterPages=decorate)
    (output/"研究报告.md").write_text("\n".join(md),encoding="utf-8")
    print(path)


if __name__=="__main__":main()
