"""Build and verify serialized KV storage and optional attention on an existing CUDA host."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import time

from check_rmsnorm_cuda import exited_ok, reject_constant, sanitizer_clean, sha256, unique_object
from gpu_preflight import CommandInterrupted, run_command, termination_as_interrupt

HOST = {"host_checks": "passed", "device_execution": False}
SOURCES = (
    "CMakeLists.txt", "include/kvlab/kv_layout.hpp", "include/kvlab/gpu_kv_cache.hpp",
    "src/allocator/kv_layout.cpp", "src/runtime/gpu_kv_cache.cu", "tests/cuda/kv_cache_cuda_check.cu",
    "include/kvlab/page_pool.hpp", "include/kvlab/page_lease.hpp", "include/kvlab/request_state.hpp",
    "src/allocator/page_pool.cpp", "src/allocator/page_lease.cpp", "src/allocator/request_state.cpp",
    "include/kvlab/attention_reference.hpp", "include/kvlab/gpu_attention.hpp",
    "src/reference/attention_reference.cpp", "src/kernels/attention_reference.cu",
    "tests/cuda/attention_cuda_check.cu",
    "src/kernels/attention_online.cu", "src/kernels/attention_online.cuh",
    "scripts/check_kv_cache_cuda.py", "scripts/check_rmsnorm_cuda.py", "scripts/gpu_preflight.py",
)


def checker_passed(record, mode):
    if not exited_ok(record):
        return False
    try:
        lines = [json.loads(line, object_pairs_hook=unique_object, parse_constant=reject_constant)
                 for line in record["stdout"].splitlines()]
        if not lines or lines[0] != HOST or lines[0]["device_execution"] is not False:
            return False
        if mode == "host-only":
            return len(lines) == 1
        expected = {(1, 3), (2, 33)}
        if mode == "full":
            expected.update(((1, 1), (3, 7), (2, 128), (4, 129)))
        if (lines[-1] != dict(status="passed", device_execution=True, cases=len(expected))
                or lines[-1]["device_execution"] is not True):
            return False
        for row in lines[1:-1]:
            for field in ("heads", "head_dim", "page_tokens", "appends", "recovered_pages"):
                if type(row[field]) is not int:
                    return False
            shape = (row["heads"], row["head_dim"])
            if (shape not in expected or row["page_tokens"] != 4 or row["appends"] != 8
                    or row["recovered_pages"] != 8 or row["bitwise_equal"] is not True):
                return False
            expected.remove(shape)
        return not expected
    except (ValueError, KeyError, TypeError, AttributeError):
        return False


def attention_cases(mode, online=False):
    if online:
        shapes = [(s, 1, 32) for s in (1, 4, 5, 16, 17, 33, 65)] + [(17, 3, 32)]
        if mode == "full":
            shapes = [(s, h, 32) for h in (1, 3, 32)
                      for s in (1, 3, 4, 5, 9, 15, 16, 17, 31, 32, 33, 65, 129, 4096)]
        return {(s, h, d, p) for s, h, d in shapes for p in ("varying", "equal", "sharp", "rescale")}

    shapes = [(s, 1, 3) for s in (1, 3, 4, 5, 9)] + [(5, 2, 33)]
    if mode == "full":
        shapes = [(s, h, d) for h, d in ((1, 1), (1, 3), (2, 33), (3, 129), (1, 256), (32, 3))
                  for s in (1, 3, 4, 5, 9, 127, 128, 129, 4096)]
    return {(s, h, d, p) for s, h, d in shapes for p in ("varying", "equal", "sharp")}


def attention_passed(record, mode, online=False):
    component = "attention_online" if online else "attention"
    if not exited_ok(record):
        return False
    try:
        lines = [json.loads(line, object_pairs_hook=unique_object, parse_constant=reject_constant)
                 for line in record["stdout"].splitlines()]
        if not lines or lines[0] != dict(HOST, component=component) or lines[0]["device_execution"] is not False:
            return False
        if mode == "host-only":
            return len(lines) == 1
        expected = attention_cases(mode, online)
        if (lines[-1] != dict(status="passed", component=component, device_execution=True, cases=len(expected))
                or lines[-1]["device_execution"] is not True
                or type(lines[-1]["cases"]) is not int
                or lines[-2] != dict(lifecycle="passed", recovered_pages=12)
                or type(lines[-2]["recovered_pages"]) is not int):
            return False
        for row in lines[1:-2]:
            if any(type(row[k]) is not int for k in ("tokens", "heads", "head_dim")):
                return False
            key = (row["tokens"], row["heads"], row["head_dim"], row["pattern"])
            if key not in expected or row["storage_unchanged"] is not True:
                return False
            fields = ["contiguous_max_abs_error", "paged_max_abs_error",
                      "contiguous_max_lse_error", "paged_max_lse_error"]
            if online:
                fields += ["online_max_abs_error", "online_max_lse_error"]
            for field in fields:
                value = row[field]
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    return False
            expected.remove(key)
        return not expected
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--host-only", action="store_true")
    mode.add_argument("--run-gpu", action="store_true")
    parser.add_argument("--attention", action="store_true", help="validate attention after the storage gates")
    parser.add_argument("--online", action="store_true", help="validate online D=32 after storage and reference gates")
    parser.add_argument("--cuda-arch", required=True)
    parser.add_argument("--cuda-compiler", type=Path)
    parser.add_argument("--max-seconds", type=int, default=600)
    args = parser.parse_args(argv)
    if os.name != "posix":
        parser.error("POSIX process-group runner required")
    if not re.fullmatch(r"[0-9]{2,3}", args.cuda_arch) or not 1 <= args.max_seconds <= 1800:
        parser.error("numeric CUDA architecture and deadline between 1 and 1800 seconds required")
    if args.cuda_compiler and not args.cuda_compiler.is_absolute():
        parser.error("--cuda-compiler must be absolute")
    if args.online:
        args.attention = True
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    build = output / "build"
    target = output / "validation.json"
    deadline = time.monotonic() + args.max_seconds
    report = dict(schema_version=1, component="kv_cache_attention_online" if args.online else "kv_cache_attention" if args.attention else "kv_cache", hardware_checks_passed=False,
                  mode="gpu" if args.run_gpu else "host-only", status="running",
                  started_utc=datetime.now(timezone.utc).isoformat(), cuda_arch=args.cuda_arch,
                  max_seconds=args.max_seconds, commands={}, checks={},
                  source_sha256={name: sha256(root / name) for name in SOURCES})

    def save():
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temporary.replace(target)

    def run(name, command, limit=30):
        report["active_command"] = name
        save()
        remaining = deadline - time.monotonic()
        try:
            record = run_command(command, min(limit, remaining)) if remaining > 0 else dict(
                argv=list(map(str, command)), status="timed_out", returncode=None,
                stdout="", stderr="overall deadline exhausted", elapsed_seconds=0)
        except CommandInterrupted as error:
            report["commands"][name] = error.record
            save()
            raise
        report["commands"][name] = record
        save()
        return record

    def require(name, passed):
        report["checks"][name] = passed
        if not passed:
            report["status"] = "failed_" + name
            raise ValueError("required check failed: " + name)
        save()

    save()
    try:
        for name, command in {
            "git": ["git", "-C", root, "rev-parse", "HEAD"],
            "git_status": ["git", "-C", root, "status", "--porcelain", "--untracked-files=no"],
            "nvcc_version": [args.cuda_compiler or "nvcc", "--version"],
            "cmake_version": ["cmake", "--version"], "ninja_version": ["ninja", "--version"],
        }.items():
            run(name, command)
        configure = ["cmake", "-S", root, "-B", build, "-G", "Ninja", "-DBUILD_TESTING=OFF",
                     "-DCMAKE_BUILD_TYPE=Release", "-DKVLAB_ENABLE_CUDA=ON",
                     "-DCMAKE_CUDA_ARCHITECTURES=" + args.cuda_arch]
        if args.cuda_compiler:
            configure.append("-DCMAKE_CUDA_COMPILER=" + str(args.cuda_compiler))
        require("configure", exited_ok(run("configure", configure, 120)))
        components = [("", "kv_cache_cuda_check", checker_passed, [])]
        if args.attention:
            components.append(("attention_", "attention_cuda_check", attention_passed, []))
        if args.online:
            components.append(("online_", "attention_cuda_check",
                               lambda record, mode: attention_passed(record, mode, online=True), ["online"]))
        targets = list(dict.fromkeys(name for _, name, _, _ in components))
        require("build", exited_ok(run("build", ["cmake", "--build", build, "--target",
                                               *targets, "--parallel", "2"], 180)))
        if args.run_gpu:
            run("gpu_inventory", ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap",
                                  "--format=csv,noheader"])
            run("sanitizer_version", ["compute-sanitizer", "--version"])
        for prefix, target_name, passed, suffix in components:
            binary = build / target_name
            report[prefix + "binary_sha256"] = sha256(binary)
            require(prefix + "host", passed(run(prefix + "host", [binary, "--host-only", *suffix]), "host-only"))
            if args.run_gpu:
                require(prefix + "smoke", passed(run(prefix + "smoke", [binary, "--smoke", *suffix], 60), "smoke"))
                for tool in ("memcheck", "racecheck", "synccheck"):
                    name = prefix + tool
                    log = output / (name + ".log")
                    record = run(name, ["compute-sanitizer", "--tool", tool, "--error-exitcode", "99",
                                       "--print-level", "info", "--log-file", str(log).replace("%", "%%"),
                                       binary, "--smoke", *suffix], 120)
                    text = log.read_text() if log.is_file() else ""
                    record["sanitizer_log"] = text
                    require(name, passed(record, "smoke") and sanitizer_clean(text, tool))
                require(prefix + "full", passed(run(prefix + "full", [binary, "--full", *suffix], 120), "full"))
        require("sources_unchanged", report["source_sha256"] == {n: sha256(root / n) for n in SOURCES})
        for prefix, target_name, _, _ in components:
            require(prefix + "binary_unchanged", report[prefix + "binary_sha256"] == sha256(build / target_name))
        report["hardware_checks_passed"] = args.run_gpu
        report["status"] = "hardware_verified" if args.run_gpu else "host_verified"
        return 0
    except KeyboardInterrupt:
        report["status"] = "interrupted"
        return 130
    except (OSError, ValueError) as error:
        if report["status"] == "running":
            report["status"] = "failed_runner"
        report["error"] = str(error)
        return 2
    finally:
        if report["status"] == "running":
            report["status"] = "interrupted_or_failed"
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        save()
        print(f"{report['status']}; hardware_checks_passed={report['hardware_checks_passed']}; report={target}")


if __name__ == "__main__":
    with termination_as_interrupt():
        raise SystemExit(main())
