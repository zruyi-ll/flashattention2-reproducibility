"""FlashAttention-2 course reproduction: correctness, speed, and memory.

No model checkpoints or training datasets are needed. Benchmark results are
attention-operator measurements, not complete language-model speedups.
"""

import argparse
import csv
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time


BACKENDS = ["eager", "sdpa_math", "sdpa_auto", "flash_attn_2"]


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["plan", "check", "smoke", "matrix"], default="smoke")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dtype", choices=["float16", "bfloat16"], default="bfloat16")
    p.add_argument("--include-cuda-graph", action="store_true")
    p.add_argument("--builtin-only", action="store_true", help="Run available PyTorch baselines before the standalone FA2 wheel is installed.")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--order-seed", type=int, default=20261204)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--verify-worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--backend", choices=BACKENDS + ["flash_attn_2_graph", "sdpa_auto_graph"])
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--length", type=int, default=512)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--head-dim", type=int, default=64)
    p.add_argument("--causal", type=int, choices=[0, 1], default=1)
    p.add_argument("--mode", choices=["forward", "forward_backward"], default="forward")
    return p.parse_args()


def load_torch():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; do not silently benchmark CPU.")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(20261204)
    return torch


def version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def environment(torch):
    props = torch.cuda.get_device_properties(0)
    return {
        "python": sys.version,
        "executable": sys.executable,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "flash_attn": version("flash-attn"),
        "triton": version("triton"),
        "numpy": version("numpy"),
        "einops": version("einops"),
        "matplotlib": version("matplotlib"),
        "gpu": props.name,
        "gpu_total_bytes": props.total_memory,
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "physical_gpu_index": os.environ.get("FA2_PHYSICAL_GPU_INDEX"),
        "tf32": False,
        "dropout": 0.0,
        "input_layout": "B,S,H,D (contiguous); output conversion included",
        "scope": "attention operator; excludes QKV generation, projection, transfer, optimizer",
    }


def operation(torch, backend, q, k, v, causal):
    # The common input/output layout is the layout used by flash_attn_func.
    backend = backend.removesuffix("_graph")
    if backend in {"flash_attn_2", "flash_attn_2_graph"}:
        from flash_attn import flash_attn_func

        return flash_attn_func(q, k, v, dropout_p=0.0, causal=causal)
    qh, kh, vh = (x.transpose(1, 2) for x in (q, k, v))
    if backend == "eager":
        scores = (qh @ kh.transpose(-2, -1)) * (q.shape[-1] ** -0.5)
        if causal:
            mask = torch.ones(q.shape[1], k.shape[1], device=q.device, dtype=torch.bool).triu(1)
            scores = scores.masked_fill(mask, float("-inf"))
        probabilities = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        out = probabilities @ vh
    elif backend == "sdpa_math":
        with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False):
            out = torch.nn.functional.scaled_dot_product_attention(
                qh, kh, vh, dropout_p=0.0, is_causal=causal
            )
    else:
        out = torch.nn.functional.scaled_dot_product_attention(
            qh, kh, vh, dropout_p=0.0, is_causal=causal
        )
    return out.transpose(1, 2).contiguous()


def inspect_sdpa(torch, q, k, v, causal):
    # Inspect outside timed/memory-measured sections; an automatic backend may
    # already be FlashAttention. Do not label it a naive quadratic baseline.
    try:
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            with torch.set_grad_enabled(q.requires_grad):
                operation(torch, "sdpa_auto", q, k, v, causal)
            torch.cuda.synchronize()
        return sorted({e.key for e in prof.key_averages() if "scaled_dot_product" in e.key})
    except Exception as error:
        return ["profiler unavailable: " + type(error).__name__ + ": " + str(error)]


def correctness(torch, destination, backends):
    checks = []
    all_passed = True
    for dtype in [torch.float16, torch.bfloat16]:
        for length in [127, 256, 1024]:
            for head_dim in [64, 128]:
                for causal in [False, True]:
                    shape = (2, length, 4, head_dim)
                    original = [torch.randn(shape, device="cuda", dtype=dtype) for _ in range(3)]
                    dout = torch.randn(shape, device="cuda", dtype=dtype)
                    ref_inputs = [x.float().detach().requires_grad_(True) for x in original]
                    ref_out = operation(torch, "eager", *ref_inputs, causal)
                    ref_grad = torch.autograd.grad(ref_out, ref_inputs, dout.float())
                    reference = [ref_out.detach(), *[g.detach() for g in ref_grad]]
                    reference_error = None
                    for backend in backends:
                        inputs = [x.detach().clone().requires_grad_(True) for x in original]
                        out = operation(torch, backend, *inputs, causal)
                        grads = torch.autograd.grad(out, inputs, dout)
                        errors = [
                            float((actual.float() - target).abs().max())
                            for actual, target in zip([out, *grads], reference)
                        ]
                        relative_rmse = [
                            float((actual.float() - target).square().mean().sqrt() / target.square().mean().sqrt().clamp_min(1e-12))
                            for actual, target in zip([out, *grads], reference)
                        ]
                        normalized_max = [
                            float((actual.float() - target).abs().max() / target.abs().max().clamp_min(1e-12))
                            for actual, target in zip([out, *grads], reference)
                        ]
                        if backend == "eager":
                            reference_error = errors
                        # Adapt the official test's comparison-to-PyTorch-error
                        # criterion. Record the additive allowance explicitly.
                        allowance = 1e-4 if dtype == torch.float16 else 1e-3
                        limits = [2.0 * e + allowance for e in reference_error]
                        epsilon = torch.finfo(dtype).eps
                        precision_passed = all(e <= 2 * epsilon for e in relative_rmse) and all(e <= 4 * epsilon for e in normalized_max)
                        comparison_passed = all(e <= bound for e, bound in zip(errors, limits))
                        # The official <=2x-eager-error bound is intended for
                        # the optimized FA implementation, not for another
                        # reference implementation with a different rounding
                        # order. All backends also pass a dtype-scaled check.
                        enforce_comparison = backend in {"sdpa_auto", "flash_attn_2"}
                        passed = precision_passed and (comparison_passed or not enforce_comparison)
                        all_passed = all_passed and passed
                        checks.append({
                            "backend": backend, "dtype": str(dtype), "shape": list(shape),
                            "causal": causal, "max_abs_output_dq_dk_dv": errors,
                            "limits": limits, "allowance": allowance, "passed": passed,
                            "relative_rmse": relative_rmse, "normalized_max": normalized_max,
                            "precision_limits": {"relative_rmse": 2 * epsilon, "normalized_max": 4 * epsilon},
                            "precision_passed": precision_passed,
                            "eager_error_comparison_passed": comparison_passed,
                            "eager_error_comparison_enforced": enforce_comparison,
                        })
                    del original, dout, ref_inputs, ref_out, ref_grad, reference, inputs, out, grads
    destination.write_text(json.dumps({"passed": all_passed, "checks": checks}, indent=2), encoding="utf-8")
    if not all_passed:
        raise RuntimeError("Correctness check failed; inspect correctness.json before benchmarking.")
    return len(checks)


def benchmark_worker(args):
    torch = load_torch()
    dtype = getattr(torch, args.dtype)
    shape = (args.batch, args.length, args.heads, args.head_dim)
    training = args.mode == "forward_backward"
    inputs = [torch.randn(shape, device="cuda", dtype=dtype, requires_grad=training) for _ in range(3)]
    dout = torch.randn(shape, device="cuda", dtype=dtype) if training else None
    causal = bool(args.causal)
    selected = inspect_sdpa(torch, *inputs, causal) if args.backend.startswith("sdpa_auto") else []
    graph = None
    captured_output = None
    capture_ms = 0.0
    graph_first_replay_ms = None
    if args.backend.endswith("_graph"):
        graph_backend = args.backend.removesuffix("_graph")
        if training:
            raise ValueError("This starter pack captures forward only; no unsupported backward claim.")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.no_grad():
            for _ in range(args.warmup):
                operation(torch, graph_backend, *inputs, causal)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        capture_start = time.perf_counter()
        with torch.no_grad(), torch.cuda.graph(graph):
            captured_output = operation(torch, graph_backend, *inputs, causal)
        torch.cuda.synchronize()
        capture_ms = (time.perf_counter() - capture_start) * 1000
        first_start = time.perf_counter()
        graph.replay()
        torch.cuda.synchronize()
        graph_first_replay_ms = (time.perf_counter() - first_start) * 1000
        # Check replay after replacing inputs. This guards against accidentally
        # timing a stale output or a graph that is not being replayed.
        with torch.no_grad():
            for x in inputs:
                x.copy_(torch.randn_like(x))
            graph.replay()
            expected = operation(torch, graph_backend, *inputs, causal)
            torch.cuda.synchronize()
            torch.testing.assert_close(captured_output, expected, rtol=0.01, atol=0.01)
            del expected

    def call():
        if graph is not None:
            graph.replay()
        elif training:
            result = operation(torch, args.backend, *inputs, causal)
            result.backward(dout)
            for x in inputs:
                x.grad = None
        else:
            with torch.no_grad():
                operation(torch, args.backend, *inputs, causal)

    for _ in range(args.warmup):
        call()
    torch.cuda.synchronize()
    gpu_times, wall_times = [], []
    for _ in range(args.trials):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        wall_start = time.perf_counter()
        start.record()
        for _ in range(args.repeats):
            call()
        end.record()
        end.synchronize()
        gpu_times.append(start.elapsed_time(end) / args.repeats)
        wall_times.append((time.perf_counter() - wall_start) * 1000 / args.repeats)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    call()
    torch.cuda.synchronize()
    return {
        "status": "ok", "backend": args.backend, "dtype": args.dtype,
        "batch": args.batch, "length": args.length, "heads": args.heads,
        "head_dim": args.head_dim, "causal": int(causal), "mode": args.mode,
        "gpu_ms_median": statistics.median(gpu_times),
        "wall_ms_median": statistics.median(wall_times),
        "gpu_ms_trials": gpu_times, "wall_ms_trials": wall_times,
        "graph_capture_ms": capture_ms, "graph_first_replay_ms": graph_first_replay_ms,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "sdpa_operator_events": ";".join(selected), "error": "",
    }


def configurations(args):
    backends = BACKENDS[:3] if args.builtin_only else BACKENDS
    if args.stage in {"plan", "matrix"}:
        shapes = [(max(1, 8192 // length), length, 16, 128) for length in [512, 1024, 2048, 4096, 8192]]
        masks = [0, 1]
    else:
        shapes = [(2, length, 8, 64) for length in [128, 512, 2048]]
        masks = [1]
    for batch, length, heads, dim in shapes:
        for causal in masks:
            for backend in backends:
                for mode in ["forward", "forward_backward"]:
                    yield dict(batch=batch, length=length, heads=heads, head_dim=dim, causal=causal, backend=backend, mode=mode)
            if args.include_cuda_graph:
                for backend in [b for b in backends if b in {"sdpa_auto", "flash_attn_2"}]:
                    yield dict(batch=batch, length=length, heads=heads, head_dim=dim, causal=causal, backend=backend+"_graph", mode="forward")


def main():
    args = arguments()
    if args.stage == "plan" and not args.worker:
        print(json.dumps(list(configurations(args)), indent=2))
        return
    if args.worker:
        try:
            result = benchmark_worker(args)
        except Exception as error:
            text = str(error)
            result = {**{k: getattr(args, k) for k in ["backend", "batch", "length", "heads", "head_dim", "causal", "mode", "dtype"]},
                      "status": "oom" if "out of memory" in text.lower() else "error",
                      "error": type(error).__name__ + ": " + text}
        print(json.dumps(result))
        return
    if args.verify_worker:
        torch = load_torch()
        (args.output / "environment.json").write_text(json.dumps(environment(torch), indent=2), encoding="utf-8")
        count = correctness(torch, args.output / "correctness.json", BACKENDS[:3] if args.builtin_only else BACKENDS)
        print(f"Correctness passed: {count} output-and-gradient comparisons", flush=True)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "results.csv").exists() or (args.output / "environment.json").exists():
        raise FileExistsError("Choose a fresh output directory; do not overwrite or mix benchmark runs.")
    (args.output / "arguments.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf-8")
    verify_command = [sys.executable, str(Path(__file__).resolve()), "--verify-worker", "--stage", "check", "--output", str(args.output)]
    if args.builtin_only:
        verify_command.append("--builtin-only")
    verify = subprocess.run(
        verify_command,
        capture_output=True, text=True,
    )
    (args.output / "correctness.stderr.log").write_text(verify.stderr, encoding="utf-8")
    print(verify.stdout, end="", flush=True)
    if verify.returncode:
        raise RuntimeError("Correctness subprocess failed; inspect correctness.stderr.log and correctness.json.")
    if args.stage == "check":
        return
    # Correctness runs in a terminated child. The coordinator never initializes
    # CUDA, and each measured configuration gets a fresh process and allocator.
    fields = ["status", "backend", "dtype", "batch", "length", "heads", "head_dim", "causal", "mode",
              "gpu_ms_median", "wall_ms_median", "peak_allocated_mib", "peak_reserved_mib", "sdpa_operator_events", "error",
              "graph_capture_ms", "graph_first_replay_ms"]
    failures = 0
    errors = 0
    configs = list(configurations(args))
    random.Random(args.order_seed).shuffle(configs)
    (args.output / "configuration_order.json").write_text(json.dumps(configs, indent=2), encoding="utf-8")
    with (args.output / "results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for config in configs:
            command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--output", str(args.output),
                       "--dtype", args.dtype, "--warmup", str(args.warmup), "--repeats", str(args.repeats), "--trials", str(args.trials)]
            for key, value in config.items():
                command.extend(["--" + key.replace("_", "-"), str(value)])
            run = subprocess.run(command, capture_output=True, text=True)
            worker_id = "_".join(str(config[k]) for k in ["backend", "mode", "batch", "length", "causal"])
            (args.output / (worker_id + ".stderr.log")).write_text(run.stderr, encoding="utf-8")
            try:
                result = json.loads(run.stdout.strip().splitlines()[-1])
            except (IndexError, json.JSONDecodeError):
                result = {**config, "dtype": args.dtype, "status": "error", "error": run.stderr[-2000:] or run.stdout[-2000:]}
            if result["status"] != "ok":
                failures += 1
            if result["status"] == "error":
                errors += 1
            with (args.output / "samples.jsonl").open("a", encoding="utf-8") as sample_file:
                sample_file.write(json.dumps(result) + "\n")
            writer.writerow({key: result.get(key, "") for key in fields})
            file.flush()
            print(json.dumps(result), flush=True)
    print(f"Saved results.csv; non-ok cases: {failures}. OOM is a measured limit, not a speedup value.", flush=True)
    if errors:
        sys.exit(2)


if __name__ == "__main__":
    main()
