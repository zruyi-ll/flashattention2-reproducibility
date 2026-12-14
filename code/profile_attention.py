"""Save CPU/CUDA traces and allocation events for equal attention workloads."""
import argparse
import json
from pathlib import Path
import time
from benchmark_fa2 import load_torch, operation


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch=load_torch()
    q,k,v=[torch.randn(2,2048,8,64,device="cuda",dtype=torch.bfloat16) for _ in range(3)]
    rows=[]
    for backend in ["eager","sdpa_math","sdpa_auto","flash_attn_2"]:
        with torch.no_grad():
            for _ in range(10):operation(torch,backend,q,k,v,True)
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],profile_memory=True,record_shapes=True) as profile:
            with torch.no_grad():
                for _ in range(5):operation(torch,backend,q,k,v,True)
            torch.cuda.synchronize()
        profile.export_chrome_trace(str(args.output/(backend+".trace.json")))
        ops=[]
        for event in profile.key_averages(group_by_input_shape=True):
            ops.append({"name":event.key,"count":event.count,"input_shapes":event.input_shapes,
                "self_cpu_us":event.self_cpu_time_total,"self_cuda_us":getattr(event,"self_cuda_time_total",0),
                "self_cpu_memory_bytes":event.self_cpu_memory_usage,"self_cuda_memory_bytes":getattr(event,"self_cuda_memory_usage",0)})
        (args.output/(backend+".operators.json")).write_text(json.dumps(ops,indent=2),encoding="utf-8")
        trace=json.loads((args.output/(backend+".trace.json")).read_text())
        events=[e for e in trace["traceEvents"] if e.get("cat")=="kernel"]
        rows.append({"backend":backend,"repeats":5,"kernel_events":len(events),"kernel_us_sum":sum(e.get("dur",0) for e in events),
            "operator_positive_allocation_bytes_sum":sum(max(0,e["self_cuda_memory_bytes"]) for e in ops),
            "largest_operator_allocations":sorted([e for e in ops if e["self_cuda_memory_bytes"]>0],key=lambda e:e["self_cuda_memory_bytes"],reverse=True)[:5],
            "note":"Allocation event sum is cumulative operator allocation, not peak memory or DRAM bytes"})
    (args.output/"summary.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
    print(json.dumps(rows,indent=2))


if __name__=="__main__":main()
