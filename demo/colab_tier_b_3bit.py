"""Colab-side driver for the KVHawk Tier B 3-bit demo (executed via `colab exec -f`), Colab L4.

Expects `/content/kvhawk_src.tar.gz` (pyproject.toml + README.md + src/) uploaded beforehand.
Installs kvhawk + a Gemma-4 capable transformers, pre-downloads `google/gemma-4-26B-A4B-it` (so the
mint/serve "model load" numbers are disk -> streaming W4A16 quantize, not network), then runs
`kvhawk demo --gpu` (default backend = 3-bit pre-RoPE paged .kvimage) and tees the transcript to
/content/transcript_tier_b_3bit.txt and JSON to /content/tier_b_3bit.json.

Set KVH_SKIP_SETUP=1 to re-run only the demo step on an already-provisioned session.
"""
import os
import subprocess
import sys
import time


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


MODEL = "google/gemma-4-26B-A4B-it"
sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")
sh("rm -rf /content/kvhawk && mkdir -p /content/kvhawk && tar -xzf /content/kvhawk_src.tar.gz -C /content/kvhawk")
if os.environ.get("KVH_SKIP_SETUP") != "1":
    sh(f"{sys.executable} -m pip install -q '/content/kvhawk' 'transformers>=5.19.0' accelerate safetensors 2>&1 | tail -3")
    t0 = time.time()
    sh(f"{sys.executable} -c \"from huggingface_hub import snapshot_download; "
       f"p=snapshot_download('{MODEL}', allow_patterns=['*.json','*.safetensors','tokenizer*','*.model','*.jinja'], max_workers=16); print(p)\"")
    print(f"model download {time.time() - t0:.1f}s", flush=True)
else:
    sh(f"{sys.executable} -m pip install -q --no-deps --force-reinstall '/content/kvhawk' 2>&1 | tail -2")
sh(f"{sys.executable} -c \"import torch, transformers, triton; print('torch', torch.__version__, 'cuda', torch.version.cuda, "
   f"'transformers', transformers.__version__, 'triton', triton.__version__)\"")
sh("cd /content && kvhawk demo --gpu --no-color --keep --kvimage-dir /content/tierb3b --json /content/tier_b_3bit.json 2>&1 "
   "| grep -v 'Warning: You are sending unauthenticated' | tee /content/transcript_tier_b_3bit.txt", check=False)
print("COLAB_TIER_B_3BIT_DONE", flush=True)
