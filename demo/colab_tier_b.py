"""Colab-side driver for the KVHawk Tier B demo (executed via `colab exec -f`).

Expects `/content/kvhawk_src.tar.gz` (pyproject.toml + README.md + src/) uploaded beforehand.
Installs kvhawk + a Gemma-4 capable transformers, then runs `kvhawk demo --gpu` and tees the
transcript to /content/transcript_tier_b.txt and JSON to /content/tier_b.json.
"""
import subprocess
import sys


def sh(cmd: str, check: bool = True) -> int:
    print(f"$ {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if check and rc != 0:
        raise SystemExit(f"command failed rc={rc}: {cmd}")
    return rc


sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")
sh("rm -rf /content/kvhawk && mkdir -p /content/kvhawk && tar -xzf /content/kvhawk_src.tar.gz -C /content/kvhawk")
sh(f"{sys.executable} -m pip install -q '/content/kvhawk' 'transformers>=5.19.0' accelerate 2>&1 | tail -3")
sh(f"{sys.executable} -c \"import torch, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, "
   f"'transformers', transformers.__version__)\"")
sh("cd /content && kvhawk demo --gpu --no-color --json /content/tier_b.json 2>&1 "
   "| grep -v 'Warning: You are sending unauthenticated' | tee /content/transcript_tier_b.txt", check=False)
print("COLAB_TIER_B_DONE", flush=True)
