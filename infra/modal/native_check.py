"""Run one published native validation session on a bounded Modal L4."""
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import modal


# Preserve the historical control run when no candidate is requested.
CONTROL_REVISION = "48ed5301e1a9344f6326b6169e936c24add184a0"
CANDIDATE = os.environ.get("KVLAB_FUSED_REVISION")
KV_CANDIDATE = os.environ.get("KVLAB_KV_REVISION")
ATTENTION_CANDIDATE = os.environ.get("KVLAB_ATTENTION_REVISION")
ONLINE_CANDIDATE = os.environ.get("KVLAB_ONLINE_REVISION")
choices = {"KVLAB_FUSED_REVISION": CANDIDATE, "KVLAB_KV_REVISION": KV_CANDIDATE,
           "KVLAB_ATTENTION_REVISION": ATTENTION_CANDIDATE, "KVLAB_ONLINE_REVISION": ONLINE_CANDIDATE}
if sum(value is not None for value in choices.values()) > 1:
    raise ValueError("Select one candidate per session")
for name, value in choices.items():
    if value is not None and not re.fullmatch(r"[0-9a-f]{40}", value):
        raise ValueError(f"{name} must be a full lowercase Git commit SHA")
REVISION = ONLINE_CANDIDATE or ATTENTION_CANDIDATE or KV_CANDIDATE or CANDIDATE or CONTROL_REVISION
BASE = "nvidia/cuda@sha256:4b9ed5fa8361736996499f64ecebf25d4ec37ff56e4d11323ccde10aa36e0c43"
ROOT = Path("/opt/kvlab")
image = (
    modal.Image.from_registry(BASE, add_python="3.12")
    .entrypoint([])
    .apt_install("ca-certificates", "git", "g++", "cmake", "ninja-build")
    .run_commands(
        f"git init -q {ROOT}",
        f"git -C {ROOT} fetch --depth 1 https://github.com/BIN0806/GPU-Inference.git {REVISION}",
        f"git -C {ROOT} checkout --detach FETCH_HEAD",
        "nvcc --version && compute-sanitizer --version && cmake --version",
    )
)
app = modal.App("kvlab-native-validation")


@app.function(image=image, gpu="L4", cpu=1.0, memory=4096, max_containers=1,
              retries=0, timeout=720, scaledown_window=5)
def validate(paired: bool = False, kv_cache: bool = False, attention: bool = False, online: bool = False) -> tuple[int, bytes]:
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "session"
        script = "check_kv_cache_cuda.py" if kv_cache or attention or online else "check_rmsnorm_cuda.py"
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / script),
             "--run-gpu", "--cuda-arch", "89", "--max-seconds", "600",
             "--output", str(output)] + (["--implementation", "fused", "--paired-timing"] if paired else []) + (["--online"] if online else ["--attention"] if attention else []),
            cwd=ROOT, check=False,
        )
        # A failed gate can produce the most useful report of the session.
        return result.returncode, (output / "validation.json").read_bytes()


@app.local_entrypoint()
def main(output: str):
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=False)
    paired = CANDIDATE is not None
    code, contents = validate.remote(paired, KV_CANDIDATE is not None, ATTENTION_CANDIDATE is not None, ONLINE_CANDIDATE is not None)
    report_file = destination / "validation.json"
    report_file.write_bytes(contents)
    report = json.loads(contents)
    if (code != 0 or report.get("status") != "hardware_verified"
            or report.get("hardware_checks_passed") is not True
            or (ONLINE_CANDIDATE is not None and (report.get("component") != "kv_cache_attention_online"
                or report.get("checks", {}).get("online_full") is not True))
            or (ATTENTION_CANDIDATE is not None and report.get("component") != "kv_cache_attention")
            or (KV_CANDIDATE is not None and report.get("component") != "kv_cache")
            or (paired and (report.get("implementation") != "fused"
                            or report.get("checks", {}).get("paired_timing") is not True))
            or report["commands"]["git"]["stdout"].strip() != REVISION):
        raise RuntimeError(f"Native L4 validation failed for {REVISION} (native exit {code}). See {report_file}")
    print(f"Native L4 validation passed for {REVISION}. Evidence: {report_file}")
