#!/usr/bin/env bash
# Run from an extracted submission. 'check' exercises the same environment as 'full'.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
project=$(pwd -P)
mode=${1:-full}
case "$mode" in full|check) ;; *) echo 'Usage: bash run_gpu.sh [check|full]' >&2; exit 2;; esac
[[ "$(uname -s)/$(uname -m)" == Linux/x86_64 ]] || { echo 'Requires Linux x86_64.' >&2; exit 2; }
command -v nvidia-smi >/dev/null || { echo 'NVIDIA driver and nvidia-smi required.' >&2; exit 2; }
gpu=${GPU_INDEX:-0}
[[ "$gpu" =~ ^[0-9]+$ ]] || { echo 'GPU_INDEX must be a physical GPU index.' >&2; exit 2; }
read -r used load < <(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
if (( used > 512 || load > 5 )); then echo "GPU $gpu is busy. Select an idle card with GPU_INDEX." >&2; exit 2; fi
CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES FA2_PHYSICAL_GPU_INDEX="$gpu" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
if [[ -n "${FA2_PYTHON:-}" ]]; then
    python="$FA2_PYTHON"
else
    command -v python3.10 >/dev/null || { echo 'Install Python 3.10 with venv support first.' >&2; exit 2; }
    python3.10 -m venv .venv
    python="$project/.venv/bin/python"
    "$python" -m pip install 'torch==2.2.2' --index-url https://download.pytorch.org/whl/cu121
    "$python" -m pip install -r code/requirements.txt
fi
"$python" - <<'PY'
import sys, torch, flash_attn
assert sys.version_info[:2] == (3,10), "Expected Python 3.10"
assert torch.__version__.split('+')[0]=='2.2.2' and torch.version.cuda=='12.1', "Expected torch 2.2.2 CUDA 12.1"
assert flash_attn.__version__=='2.7.4.post1', "Expected flash-attn 2.7.4.post1"
assert torch.cuda.is_available() and torch.cuda.get_device_capability()[0]==8, "Expected an Ampere or Ada CUDA GPU"
print(torch.cuda.get_device_name(0), torch.__version__, flash_attn.__version__, flush=True)
PY
runs=${FA2_RUNS:-"$project/runs"}
mkdir -p -- "$runs"
out=$(mktemp -d -- "$runs/$mode-XXXXXXXX")
echo "Run directory: $out"
if [[ "$mode" == check ]]; then
    "$python" code/benchmark_fa2.py --stage check --output "$out/check"
    exit 0
fi
for cfg in smoke-bfloat16 matrix-bfloat16 matrix-float16; do
    "$python" code/benchmark_fa2.py --stage "${cfg%-*}" --dtype "${cfg#*-}" --include-cuda-graph --warmup 10 --repeats 30 --trials 7 --output "$out/$cfg"
done
"$python" code/benchmark_language_model.py --data data/input.txt --output "$out/language_model" --trials 7 --repeats 20 --steps 120
"$python" code/profile_attention.py --output "$out/profiler"
"$python" - "$out" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
(p/'micro_runs.json').write_text(json.dumps([str((p/n).resolve()) for n in ('smoke-bfloat16','matrix-bfloat16','matrix-float16')]))
PY
"$python" code/analyze_formal.py --runs "$out/micro_runs.json" --lm "$out/language_model" --output "$out/analysis"
echo "COMPLETE $out"
