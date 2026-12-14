"""Analyze formal microbenchmarks and the real-text model workload."""
import argparse
import csv
import json
from pathlib import Path
import statistics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,required=True,help="JSON list of microbenchmark run directories")
    p.add_argument("--lm",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    rows=[];checks=[];environments=[]
    for directory in json.loads(args.runs.read_text()):
        directory=Path(directory)
        env=json.loads((directory/"environment.json").read_text());environments.append(env)
        check=json.loads((directory/"correctness.json").read_text());checks.append({"run":directory.name,"passed":check["passed"],"count":len(check["checks"]),"checks":check["checks"]})
        for line in (directory/"samples.jsonl").read_text().splitlines():
            row=json.loads(line);row["run"]=directory.name;rows.append(row)
    model=[json.loads(line) for line in (args.lm/"results.jsonl").read_text().splitlines()]
    good=[r for r in rows if r["status"]=="ok"]
    def cv(values):
        return statistics.stdev(values)/statistics.mean(values) if len(values)>1 else 0
    for row in good:
        row["wall_cv"]=cv(row["wall_ms_trials"])
    def micro(backend,dtype,length,causal=1,mode="forward_backward",scope="matrix"):
        values=[r for r in good if r["backend"]==backend and r["dtype"]==dtype and r["length"]==length and r["causal"]==causal and r["mode"]==mode and r["run"].startswith(scope)]
        return values[0] if values else None
    comparisons=[]
    for dtype in ["float16","bfloat16"]:
        for causal in [0,1]:
            for length in [512,1024,2048,4096,8192]:
                a=micro("sdpa_math",dtype,length,causal);b=micro("flash_attn_2",dtype,length,causal);c=micro("sdpa_auto",dtype,length,causal)
                if a and b:
                    comparisons.append({"dtype":dtype,"causal":causal,"length":length,
                        "math_ms":a["wall_ms_median"],"fa2_ms":b["wall_ms_median"],"speedup_math_to_fa2":a["wall_ms_median"]/b["wall_ms_median"],
                        "math_mib":a["peak_allocated_mib"],"fa2_mib":b["peak_allocated_mib"],"memory_reduction_percent":100*(1-b["peak_allocated_mib"]/a["peak_allocated_mib"]),
                        "auto_ms":c["wall_ms_median"] if c else None,"speedup_auto_to_fa2":c["wall_ms_median"]/b["wall_ms_median"] if c else None})
    graphs=[]
    for scope in ["smoke","matrix"]:
        for length in ([128,512,2048] if scope=="smoke" else [512,1024,2048,4096,8192]):
            for backend in ["sdpa_auto","flash_attn_2"]:
                a=micro(backend,"bfloat16",length,1,"forward",scope);b=micro(backend+"_graph","bfloat16",length,1,"forward",scope)
                if a and b:
                    delta=a["wall_ms_median"]-b["wall_ms_median"]
                    graphs.append({"scope":scope,"length":length,"backend":backend,"regular_ms":a["wall_ms_median"],"graph_ms":b["wall_ms_median"],
                        "speedup":a["wall_ms_median"]/b["wall_ms_median"],"capture_ms":b["graph_capture_ms"],
                        "break_even_replays":b["graph_capture_ms"]/delta if delta>0 else None,
                        "regular_reserved_mib":a["peak_reserved_mib"],"graph_reserved_mib":b["peak_reserved_mib"]})
    model_comparisons=[]
    for length in [128,512,2048]:
        for mode in ["inference","train_step"]:
            def lookup(backend):
                return next((r for r in model if r["status"]=="ok" and r["length"]==length and r["mode"]==mode and r["backend"]==backend),None)
            a=lookup("sdpa_math");b=lookup("flash_attn_2");c=lookup("sdpa_auto");g=lookup("flash_attn_2_graph")
            if a and b:
                model_comparisons.append({"length":length,"mode":mode,"math_ms":a["wall_ms_median"],"fa2_ms":b["wall_ms_median"],
                    "speedup":a["wall_ms_median"]/b["wall_ms_median"],"math_mib":a["peak_allocated_mib"],"fa2_mib":b["peak_allocated_mib"],
                    "math_tokens_per_second":a["tokens_per_second"],"fa2_tokens_per_second":b["tokens_per_second"],
                    "auto_ms":c["wall_ms_median"] if c else None,"graph_ms":g["wall_ms_median"] if g else None})
    correctness_items=[r for c in checks for r in c["checks"] if r["backend"]=="flash_attn_2"]
    summary={"micro_total":len(rows),"micro_success":len(good),"micro_non_ok":[r for r in rows if r["status"]!="ok"],
        "correctness_runs":[{k:v for k,v in x.items() if k!="checks"} for x in checks],
        "fa2_max_output_relative_rmse":max(x["relative_rmse"][0] for x in correctness_items),
        "fa2_max_gradient_relative_rmse":max(max(x["relative_rmse"][1:]) for x in correctness_items),
        "environments":environments,"comparisons":comparisons,"graphs":graphs,"model_comparisons":model_comparisons,
        "model_validation":[r for r in model if r["mode"]=="validate"],"learning":[r for r in model if r["mode"]=="learning"],
        "model_non_ok":[r for r in model if r["status"]!="ok"],"max_wall_cv":max(r["wall_cv"] for r in good),
        "noisy_cases":[r for r in good if r["wall_cv"]>0.15]}
    (args.output/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    with (args.output/"all_micro_results.csv").open("w",newline="",encoding="utf-8") as f:
        fields=["run","status","backend","dtype","batch","length","heads","head_dim","causal","mode","wall_ms_median","gpu_ms_median","peak_allocated_mib","peak_reserved_mib","wall_cv"]
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");writer.writeheader();writer.writerows(good)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    colors={"eager":"#7a7a7a","sdpa_math":"#bd5f2b","sdpa_auto":"#267998","flash_attn_2":"#28633b","flash_attn_2_graph":"#654896"}
    labels={"eager":"Explicit attention","sdpa_math":"SDPA math","sdpa_auto":"SDPA auto","flash_attn_2":"Official FA2","flash_attn_2_graph":"FA2 + CUDA Graph"}
    lengths=[512,1024,2048,4096,8192]
    for dtype in ["bfloat16","float16"]:
        fig,axes=plt.subplots(1,2,figsize=(10,3.7),constrained_layout=True)
        for causal,ax in zip([0,1],axes):
            for backend in ["eager","sdpa_math","sdpa_auto","flash_attn_2"]:
                points=[micro(backend,dtype,l,causal) for l in lengths];points=[r for r in points if r]
                ax.plot([r["length"] for r in points],[r["wall_ms_median"] for r in points],"o-",label=labels[backend],color=colors[backend])
            ax.set_xscale("log",base=2);ax.set_yscale("log");ax.set_xticks(lengths,[str(x) for x in lengths]);ax.set_xlabel("Sequence length");ax.set_ylabel("Forward + backward (ms)");ax.set_title("Causal" if causal else "Non-causal");ax.grid(alpha=.2)
        axes[0].legend(fontsize=8)
        fig.suptitle(f"{environments[0]['gpu']}, {dtype}, batch x length = 8192, H=16, D=128")
        fig.savefig(args.output/("time_"+dtype+".png"),dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.7),constrained_layout=True)
    for ax,mode in zip(axes,["forward","forward_backward"]):
        for backend in ["eager","sdpa_math","sdpa_auto","flash_attn_2"]:
            points=[micro(backend,"bfloat16",l,1,mode) for l in lengths];points=[r for r in points if r]
            ax.plot([r["length"] for r in points],[r["peak_allocated_mib"] for r in points],"o-",label=labels[backend],color=colors[backend])
        ax.set_xscale("log",base=2);ax.set_yscale("log");ax.set_xticks(lengths,[str(x) for x in lengths]);ax.set_xlabel("Sequence length");ax.set_ylabel("Peak allocated (MiB)");ax.set_title(mode.replace("_"," "));ax.grid(alpha=.2)
    axes[0].legend(fontsize=8);fig.suptitle("BF16 causal attention, fixed token budget per batch")
    fig.savefig(args.output/"memory_bfloat16.png",dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.7),constrained_layout=True)
    for ax,scope in zip(axes,["smoke","matrix"]):
        sub=[r for r in graphs if r["backend"]=="flash_attn_2" and r["scope"]==scope]
        ax.plot([r["length"] for r in sub],[r["regular_ms"]*1000 for r in sub],"o-",label="FA2 regular",color=colors["flash_attn_2"])
        ax.plot([r["length"] for r in sub],[r["graph_ms"]*1000 for r in sub],"s-",label="FA2 + CUDA Graph",color=colors["flash_attn_2_graph"])
        ax.set_xscale("log",base=2);ax.set_xlabel("Sequence length");ax.set_ylabel("Forward wall time (microseconds)");ax.set_title("Small workload, B=2,H=8,D=64" if scope=="smoke" else "Fixed token budget, H=16,D=128");ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(args.output/"cuda_graph.png",dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.7),constrained_layout=True)
    for ax,mode in zip(axes,["inference","train_step"]):
        for backend in ["eager","sdpa_math","sdpa_auto","flash_attn_2"]+(["flash_attn_2_graph"] if mode=="inference" else []):
            points=sorted([r for r in model if r["status"]=="ok" and r["backend"]==backend and r["mode"]==mode],key=lambda r:r["length"])
            ax.plot([r["length"] for r in points],[r["wall_ms_median"] for r in points],"o-",label=labels[backend],color=colors[backend])
        ax.set_xscale("log",base=2);ax.set_yscale("log");ax.set_xticks([128,512,2048],["128","512","2048"]);ax.set_xlabel("Sequence length");ax.set_ylabel("Complete step (ms)");ax.set_title(mode);ax.grid(alpha=.2)
    axes[0].legend(fontsize=8);fig.suptitle("4-layer, 13.7M-parameter Transformer on Tiny Shakespeare; B=4")
    fig.savefig(args.output/"language_model.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.2,3.2),constrained_layout=True)
    for row in summary["learning"]:
        ax.plot([v["step"] for v in row["curve"]],[v["validation_loss"] for v in row["curve"]],"o-",label=labels[row["backend"]],color=colors[row["backend"]])
    ax.set_xlabel("Training step");ax.set_ylabel("Held-out cross-entropy");ax.set_title("Learning sanity check, 120 steps, same initialization and batches");ax.grid(alpha=.2);ax.legend()
    fig.savefig(args.output/"learning.png",dpi=180);plt.close(fig)
    print(json.dumps({k:v for k,v in summary.items() if k not in ["environments","noisy_cases","micro_non_ok","model_validation","learning"]},indent=2))


if __name__=="__main__":main()
