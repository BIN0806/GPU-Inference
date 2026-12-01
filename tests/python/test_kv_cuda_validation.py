"""CPU tests of KV evidence parsing and gate order. Records below are synthetic."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import check_kv_cache_cuda as runner


def rows(mode):
    data = [runner.HOST.copy()]
    if mode == "host-only":
        return data
    shapes = [(1, 3), (2, 33)]
    if mode == "full":
        shapes += [(1, 1), (3, 7), (2, 128), (4, 129)]
    data += [dict(heads=h, head_dim=d, page_tokens=4, appends=8,
                  bitwise_equal=True, recovered_pages=8) for h, d in shapes]
    return data + [dict(status="passed", device_execution=True, cases=len(shapes))]


def attention_rows(mode, online=False):
    component = "attention_online" if online else "attention"
    data = [dict(runner.HOST, component=component)]
    if mode == "host-only":
        return data
    for tokens, heads, dim, pattern in sorted(runner.attention_cases(mode, online)):
        data.append(dict(tokens=tokens, heads=heads, head_dim=dim, pattern=pattern,
                         contiguous_max_abs_error=0., paged_max_abs_error=0.,
                         contiguous_max_lse_error=0., paged_max_lse_error=0.,
                         storage_unchanged=True))
        if online:
            data[-1].update(online_max_abs_error=0., online_max_lse_error=0.)
    data.append(dict(lifecycle="passed", recovered_pages=12))
    data.append(dict(status="passed", component=component, device_execution=True,
                     cases=len(runner.attention_cases(mode, online))))
    return data


def record(data):
    return dict(status="exited", returncode=0, stdout="\n".join(map(json.dumps, data)),
                stderr="", elapsed_seconds=0)


class KvEvidence(unittest.TestCase):
    def test_requires_every_unique_shape_and_lifecycle_result(self):
        for mode in ("host-only", "smoke", "full"):
            self.assertTrue(runner.checker_passed(record(rows(mode)), mode))
        full = rows("full")
        for bad in (full[:-1], full[:1] + full[2:], full[:2] + full[1:],
                    rows("smoke"), full[-1:]):
            self.assertFalse(runner.checker_passed(record(bad), "full"))

    def test_wrong_metrics_and_types_cannot_pass(self):
        for field, value in (("bitwise_equal", False), ("recovered_pages", 7),
                             ("appends", 0), ("heads", True), ("head_dim", 3.0),
                             ("page_tokens", 16)):
            data = rows("smoke")
            data[1][field] = value
            self.assertFalse(runner.checker_passed(record(data), "smoke"))
        for text in ("null", "[]", "{bad}", '{"host_checks":"passed","device_execution":false,"device_execution":false}'):
            self.assertFalse(runner.checker_passed(dict(record([]), stdout=text), "host-only"))
        self.assertFalse(runner.checker_passed(dict(record(rows("smoke")), returncode=1), "smoke"))

    def test_attention_requires_complete_matrix_and_lifecycle(self):
        self.assertEqual(len(runner.attention_cases("smoke")), 18)
        self.assertEqual(len(runner.attention_cases("full")), 162)
        for mode in ("host-only", "smoke", "full"):
            self.assertTrue(runner.attention_passed(record(attention_rows(mode)), mode))
        good = attention_rows("smoke")
        for bad in (good[1:], good[:1] + good[2:], good[:2] + good[1:],
                    good[:-2] + good[-1:], rows("smoke")):
            self.assertFalse(runner.attention_passed(record(bad), "smoke"))
        for index, field, value in ((-1, "cases", 18.0), (-2, "recovered_pages", 12.0)):
            bad = attention_rows("smoke")
            bad[index][field] = value
            self.assertFalse(runner.attention_passed(record(bad), "smoke"))
        for field, value in (("paged_max_abs_error", float("nan")), ("paged_max_lse_error", -1),
                             ("storage_unchanged", False), ("tokens", True)):
            bad = attention_rows("smoke")
            bad[1][field] = value
            self.assertFalse(runner.attention_passed(record(bad), "smoke"))

    def exercise(self, directory, mode, fail=None, attention=False, online=False):
        attention = attention or online
        output = Path(directory) / "evidence"
        def fake(command, limit):
            values = list(map(str, command))
            if "-S" in values and fail == "configure":
                return dict(record([]), returncode=1)
            if "--build" in values:
                (output / "build").mkdir()
                (output / "build/kv_cache_cuda_check").write_bytes(b"fixture binary")
                if attention:
                    (output / "build/attention_cuda_check").write_bytes(b"attention fixture binary")
            if values[0] == "compute-sanitizer" and "--tool" in values:
                tool = values[values.index("--tool") + 1]
                if fail != tool:
                    summary = ("RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)"
                               if tool == "racecheck" else "ERROR SUMMARY: 0 errors")
                    Path(values[values.index("--log-file") + 1]).write_text(summary)
            for selected in ("host-only", "smoke", "full"):
                if "--" + selected in values:
                    if any(Path(v).name == "attention_cuda_check" for v in values):
                        is_online = "online" in values
                        data = attention_rows(selected, is_online)
                        fail_name = "online_full" if is_online else "attention_full"
                        return record(data[-1:] if fail == fail_name and selected == "full" else data)
                    return record(rows(selected))
            return record([])
        with mock.patch.object(runner, "run_command", side_effect=fake), redirect_stdout(io.StringIO()):
            code = runner.main(["--output", str(output), mode, "--cuda-arch", "89"] + (["--online"] if online else ["--attention"] if attention else []))
        return code, json.loads((output / "validation.json").read_text())

    def test_host_only_and_device_runs_have_distinct_evidence(self):
        for mode in ("--host-only", "--run-gpu"):
            with tempfile.TemporaryDirectory() as directory:
                code, report = self.exercise(directory, mode)
                self.assertEqual(code, 0)
                self.assertEqual(report["hardware_checks_passed"], mode == "--run-gpu")
                self.assertEqual("full" in report["commands"], mode == "--run-gpu")
                self.assertEqual(report["component"], "kv_cache")

    def test_attention_runs_only_after_storage_and_needs_its_own_gates(self):
        for fail in (None, "memcheck", "attention_full"):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as directory:
                code, report = self.exercise(directory, "--run-gpu", fail, attention=True)
                self.assertEqual(report["component"], "kv_cache_attention")
                self.assertEqual(code == 0, fail is None)
                if fail == "memcheck":
                    self.assertNotIn("attention_host", report["commands"])
                elif fail == "attention_full":
                    self.assertEqual(report["status"], "failed_attention_full")
                else:
                    self.assertTrue(report["checks"]["attention_binary_unchanged"])
                    self.assertTrue(report["checks"]["attention_synccheck"])
                    self.assertTrue(report["hardware_checks_passed"])

    def test_online_evidence_requires_rescaling_cases_and_own_metrics(self):
        self.assertEqual(len(runner.attention_cases("smoke", True)), 32)
        self.assertEqual(len(runner.attention_cases("full", True)), 168)
        for mode in ("host-only", "smoke", "full"):
            self.assertTrue(runner.attention_passed(record(attention_rows(mode, True)), mode, True))
        data = attention_rows("full", True)
        for bad in (attention_rows("full"), data[:-1], data[:2] + data[1:],
                    [r for r in data if r.get("pattern") != "rescale"]):
            self.assertFalse(runner.attention_passed(record(bad), "full", True))
        for field, value in (("online_max_abs_error", True), ("online_max_lse_error", -1),
                             ("head_dim", 31), ("online_max_abs_error", float("nan"))):
            bad = attention_rows("full", True)
            bad[1][field] = value
            self.assertFalse(runner.attention_passed(record(bad), "full", True))
        bad = attention_rows("full", True)
        del bad[1]["online_max_abs_error"]
        self.assertFalse(runner.attention_passed(record(bad), "full", True))

    def test_online_gate_requires_storage_and_reference_success(self):
        for fail in (None, "memcheck", "attention_full", "online_full"):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as directory:
                code, report = self.exercise(directory, "--run-gpu", fail, online=True)
                self.assertEqual(code == 0, fail is None)
                self.assertEqual(report["component"], "kv_cache_attention_online")
                if fail in ("memcheck", "attention_full"):
                    self.assertNotIn("online_host", report["commands"])
                elif fail == "online_full":
                    self.assertEqual(report["status"], "failed_online_full")
                    self.assertFalse(report["hardware_checks_passed"])
                else:
                    self.assertTrue(report["checks"]["online_binary_unchanged"])
                    self.assertTrue(report["checks"]["online_synccheck"])
                    self.assertTrue(report["hardware_checks_passed"])
        with tempfile.TemporaryDirectory() as directory:
            code, report = self.exercise(directory, "--host-only", online=True)
            self.assertEqual(code, 0)
            self.assertIn("online_host", report["checks"])
            self.assertFalse(report["hardware_checks_passed"])

    def test_failed_build_or_sanitizer_stops_before_full_suite(self):
        for gate in ("configure", "memcheck", "racecheck", "synccheck"):
            with self.subTest(gate=gate), tempfile.TemporaryDirectory() as directory:
                code, report = self.exercise(directory, "--run-gpu", gate)
                self.assertEqual(code, 2)
                self.assertEqual(report["status"], "failed_" + gate)
                self.assertFalse(report["hardware_checks_passed"])
                self.assertNotIn("full", report["commands"])


if __name__ == "__main__":
    unittest.main()
