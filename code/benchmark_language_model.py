"""Real-text, end-to-end language-model workload for attention optimization.

A small four-layer causal Transformer predicts the next Tiny Shakespeare
character. This is an engineering workload, not a pretrained model benchmark.
"""
import argparse
import copy
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

from benchmark_fa2 import load_torch, operation, environment


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--worker", action="store_true")
    p.add_argument("--backend", choices=["eager", "sdpa_math", "sdpa_auto", "flash_attn_2", "sdpa_auto_graph", "flash_attn_2_graph"])
    p.add_argument("--mode", choices=["inference", "train_step", "learning", "validate"], default="train_step")
    p.add_argument("--length", type=int, default=512)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--trials", type=int, default=7)
    p.add_argument("--steps", type=int, default=120)
    return p.parse_args()


def create_model(torch, vocab_size, backend):
    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = torch.nn.Linear(512, 1536, bias=False)
            self.proj = torch.nn.Linear(512, 512, bias=False)

        def forward(self, x):
            batch, length, width = x.shape
            qkv = self.qkv(x).view(batch, length, 3, 8, 64)
            q, k, v = [qkv[:, :, i].contiguous() for i in range(3)]
            output = operation(torch, backend, q, k, v, True)
            return self.proj(output.reshape(batch, length, width))

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.ln1 = torch.nn.LayerNorm(512)
            self.attn = Attention()
            self.ln2 = torch.nn.LayerNorm(512)
            self.mlp = torch.nn.Sequential(torch.nn.Linear(512, 2048), torch.nn.GELU(), torch.nn.Linear(2048, 512))

        def forward(self, x):
            x = x + self.attn(self.ln1(x))
            return x + self.mlp(self.ln2(x))

    class LanguageModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.tokens = torch.nn.Embedding(vocab_size, 512)
            self.positions = torch.nn.Embedding(2048, 512)
            self.blocks = torch.nn.Sequential(*[Block() for _ in range(4)])
            self.norm = torch.nn.LayerNorm(512)
            self.head = torch.nn.Linear(512, vocab_size, bias=False)

        def forward(self, x):
            h = self.tokens(x) + self.positions(torch.arange(x.shape[1], device=x.device))[None]
            return self.head(self.norm(self.blocks(h)))

    return LanguageModel().cuda()


def dataset(torch, path):
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    chars = sorted(set(text))
    mapping = {c: i for i, c in enumerate(chars)}
    encoded = torch.tensor([mapping[c] for c in text], dtype=torch.long, device="cuda")
    split = int(0.9 * len(encoded))
    return encoded[:split], encoded[split:], len(chars), hashlib.sha256(raw).hexdigest()


def batch_at(torch, stream, batch, length, step):
    # All backends see the same deterministic windows at the same step.
    max_start = len(stream) - length - 1
    starts = ((torch.arange(batch, device="cuda") * 1543 + step * 7919) % max_start).long()
    offsets = torch.arange(length + 1, device="cuda")
    windows = stream[starts[:, None] + offsets[None]]
    return windows[:, :-1].contiguous(), windows[:, 1:].contiguous()


def worker(args):
    torch = load_torch()
    train, valid, vocab, data_hash = dataset(torch, args.data)
    model = create_model(torch, vocab, args.backend)
    parameter_count = sum(x.numel() for x in model.parameters())
    training = args.mode != "inference"
    model.train(training)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    x, y = batch_at(torch, train, args.batch, args.length, 0)

    def logits():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(x)

    def train_step():
        optimizer.zero_grad(set_to_none=True)
        result = logits()
        loss = torch.nn.functional.cross_entropy(result.float().reshape(-1, vocab), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        return loss

    if args.mode == "validate":
        reference=create_model(torch,vocab,"eager")
        reference.load_state_dict(model.state_dict())
        ref_logits=reference(x)
        ref_loss=torch.nn.functional.cross_entropy(ref_logits.reshape(-1,vocab),y.reshape(-1))
        ref_loss.backward()
        actual_logits=logits()
        actual_loss=torch.nn.functional.cross_entropy(actual_logits.float().reshape(-1,vocab),y.reshape(-1))
        actual_loss.backward()
        logit_relative=float((actual_logits.float()-ref_logits).square().mean().sqrt()/ref_logits.square().mean().sqrt())
        diff_norm=sum((a.grad.float()-b.grad.float()).square().sum() for a,b in zip(model.parameters(),reference.parameters()))
        ref_norm=sum(b.grad.float().square().sum() for b in reference.parameters())
        grad_relative=float((diff_norm/ref_norm).sqrt())
        loss_error=abs(float(actual_loss)-float(ref_loss))
        passed=logit_relative<=0.03 and grad_relative<=0.06 and loss_error<=0.02
        return {"status":"ok" if passed else "error","backend":args.backend,"mode":args.mode,
                "length":args.length,"batch":args.batch,"logit_relative_rmse":logit_relative,
                "gradient_relative_l2":grad_relative,"loss_abs_error":loss_error,
                "limits":{"logits":0.03,"gradient":0.06,"loss":0.02},"passed":passed,
                "parameters":parameter_count,"data_sha256":data_hash}

    if args.mode == "learning":
        @torch.no_grad()
        def validation():
            model.eval()
            values = []
            for i in range(10):
                vx, vy = batch_at(torch, valid, args.batch, args.length, i)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    output = model(vx)
                values.append(float(torch.nn.functional.cross_entropy(output.float().reshape(-1, vocab), vy.reshape(-1))))
            model.train()
            return statistics.mean(values)
        curve = [{"step": 0, "validation_loss": validation()}]
        start = time.perf_counter()
        for step in range(args.steps):
            x, y = batch_at(torch, train, args.batch, args.length, step)
            loss = train_step()
            if (step + 1) % 20 == 0:
                curve.append({"step": step + 1, "train_loss": float(loss), "validation_loss": validation()})
        torch.cuda.synchronize()
        return {"status": "ok", "backend": args.backend, "mode": args.mode, "length": args.length,
                "batch": args.batch, "parameters": parameter_count, "data_sha256": data_hash,
                "vocab_size": vocab, "steps": args.steps, "seconds": time.perf_counter()-start, "curve": curve}

    graph = None
    output = None
    capture_ms = 0.0
    if args.backend.endswith("_graph"):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.no_grad():
            for _ in range(args.warmup):
                logits()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        start = time.perf_counter()
        with torch.no_grad(), torch.cuda.graph(graph):
            output = logits()
        torch.cuda.synchronize()
        capture_ms = (time.perf_counter()-start)*1000
        with torch.no_grad():
            x2, _ = batch_at(torch, train, args.batch, args.length, 1)
            x.copy_(x2)
            graph.replay()
            expected = logits()
            torch.cuda.synchronize()
            torch.testing.assert_close(output, expected, rtol=0.02, atol=0.02)
            del x2, expected

    def call():
        if graph is not None:
            graph.replay()
        elif training:
            train_step()
        else:
            with torch.no_grad():
                logits()

    for _ in range(args.warmup):
        call()
    torch.cuda.synchronize()
    event_samples, wall_samples = [], []
    for _ in range(args.trials):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        clock = time.perf_counter()
        start.record()
        for _ in range(args.repeats):
            call()
        end.record()
        end.synchronize()
        event_samples.append(start.elapsed_time(end)/args.repeats)
        wall_samples.append((time.perf_counter()-clock)*1000/args.repeats)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    call()
    torch.cuda.synchronize()
    return {"status": "ok", "backend": args.backend, "mode": args.mode, "batch": args.batch,
            "length": args.length, "parameters": parameter_count, "data_sha256": data_hash,
            "gpu_ms_trials": event_samples, "wall_ms_trials": wall_samples,
            "gpu_ms_median": statistics.median(event_samples), "wall_ms_median": statistics.median(wall_samples),
            "tokens_per_second": args.batch*args.length*1000/statistics.median(wall_samples),
            "peak_allocated_mib": torch.cuda.max_memory_allocated()/2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved()/2**20, "capture_ms": capture_ms}


def main():
    args = cli()
    if args.worker:
        try:
            result = worker(args)
        except Exception as e:
            result = {"status": "error", "backend": args.backend, "mode": args.mode, "length": args.length, "error": type(e).__name__+": "+str(e)}
        print(json.dumps(result), flush=True)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"arguments.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf-8")
    configs=[]
    for backend in ["eager","sdpa_math","sdpa_auto","flash_attn_2"]:
        configs.append(dict(length=127,mode="validate",backend=backend,batch=2))
    for length in [128, 512, 2048]:
        for mode in ["inference", "train_step"]:
            for backend in ["eager", "sdpa_math", "sdpa_auto", "flash_attn_2"]:
                configs.append(dict(length=length, mode=mode, backend=backend, batch=4))
        for backend in ["sdpa_auto_graph", "flash_attn_2_graph"]:
            configs.append(dict(length=length, mode="inference", backend=backend, batch=4))
    for backend in ["sdpa_math", "flash_attn_2"]:
        configs.append(dict(length=128, mode="learning", backend=backend, batch=8))
    verification=[c for c in configs if c["mode"]=="validate"]
    performance=[c for c in configs if c["mode"]!="validate"]
    random.Random(20261204).shuffle(performance)
    configs=verification+performance
    (args.output/"configuration_order.json").write_text(json.dumps(configs, indent=2), encoding="utf-8")
    failures=0
    with (args.output/"results.jsonl").open("w", encoding="utf-8") as dest:
        for config in configs:
            command=[sys.executable, str(Path(__file__).resolve()), "--worker", "--data", str(args.data), "--output", str(args.output),
                     "--warmup", str(args.warmup), "--repeats", str(args.repeats), "--trials", str(args.trials), "--steps", str(args.steps)]
            for key,value in config.items():command.extend(["--"+key,str(value)])
            run=subprocess.run(command,capture_output=True,text=True)
            stem="_".join(str(config[k]) for k in ["backend","mode","length"])
            (args.output/(stem+".stderr.log")).write_text(run.stderr,encoding="utf-8")
            try:result=json.loads(run.stdout.strip().splitlines()[-1])
            except Exception:result={**config,"status":"error","error":run.stderr[-2000:]}
            failures+=result["status"]!="ok"
            dest.write(json.dumps(result)+"\n");dest.flush()
            print(json.dumps(result),flush=True)
            if config["mode"]=="validate" and result["status"]!="ok":
                raise RuntimeError("End-to-end correctness failed; stop before making performance claims")
    if failures:sys.exit(2)


if __name__=="__main__":
    main()
