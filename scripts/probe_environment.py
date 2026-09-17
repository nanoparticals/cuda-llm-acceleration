#!/usr/bin/env python3
"""Read-only local environment probe; does not benchmark or change settings."""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys


def run(argv, timeout):
    try:
        process = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8",
                                 errors="replace", timeout=timeout, shell=False)
        return {"command": argv, "exit_code": process.returncode,
                "stdout": process.stdout.strip(), "stderr": process.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"command": argv, "error": str(exc)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output")
    parser.add_argument("--torch", action="store_true", help="Import PyTorch in a bounded child process")
    parser.add_argument("--timeout", type=float, default=10)
    args = parser.parse_args()
    if args.timeout <= 0 or args.timeout > 60:
        parser.error("timeout must be >0 and <=60 seconds")
    packages = {}
    for name in ("torch", "triton", "vllm", "sglang", "tensorrt_llm", "numpy"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    commands = {}
    for name in ("nvidia-smi", "nvcc", "nsys", "ncu", "compute-sanitizer"):
        executable = shutil.which(name)
        if executable:
            flags = ["--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"] if name == "nvidia-smi" else ["--version"]
            commands[name] = run([executable] + flags, args.timeout)
        else:
            commands[name] = {"status": "not_found_on_PATH"}
    result = {
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "python": {"executable": sys.executable, "version": platform.python_version()},
        "os": platform.platform(), "cpu": platform.processor(), "logical_cpus": os.cpu_count(),
        "packages_in_this_python": packages,
        "selected_environment": {k: os.environ[k] for k in
             ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "NCCL_DEBUG", "NCCL_SOCKET_IFNAME") if k in os.environ},
        "tools": commands,
        "limitations": ["PATH absence is not proof a tool is not installed.",
                        "nvidia-smi driver CUDA support is not the installed toolkit version.",
                        "No performance measurement, remote connection or settings change performed."]}
    if args.torch:
        source = '''import json, torch
available = torch.cuda.is_available()
result = {"torch":torch.__version__,"built_cuda":torch.version.cuda,"cuda_available":available,"devices":[]}
if available:
    for i in range(torch.cuda.device_count()):
        p=torch.cuda.get_device_properties(i)
        result["devices"].append({"index":i,"name":p.name,"capability":[p.major,p.minor],"total_memory_bytes":p.total_memory,"multiprocessor_count":p.multi_processor_count})
print(json.dumps(result))
'''
        result["torch_probe"] = run([sys.executable, "-c", source], args.timeout)
    output = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(output + "\n", encoding="utf-8")
    else:
        print(output)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
