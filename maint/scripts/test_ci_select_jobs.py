"""Unit tests and repository consistency checks for maint/scripts/ci_select_jobs.py."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import ci_select_jobs as router  # noqa: E402

SAMPLE_RUNNERS = [
    {"backend": "cuda", "tags": ["self-hosted", "nvidia"], "name": "self-hosted-nvidia", "toolkit": "CUDA-auto"},
    {"backend": "rocm", "tags": ["self-hosted", "amd", "gfx942"], "name": "self-hosted-amd-gfx942", "toolkit": "ROCm-7.2"},
    {"backend": "metal", "tags": ["macos-latest"], "name": "macos-latest", "toolkit": "Metal"},
]


class SelectBackendsTest(unittest.TestCase):
    def test_docs_and_non_ci_files_skip_all_backends(self):
        result = router.select_backends(
            [
                "README.md",
                "docs/get_started/Installation.md",
                "docs/conf.py",
                "docs/_static/custom.css",
                "tilelang/backend/README.md",
                ".github/workflows/dist.yml",
                ".github/workflows/publish-docs.yml",
                ".agents/skills/tilelang-build/SKILL.md",
            ]
        )
        self.assertEqual(result.backends, frozenset())
        self.assertEqual(router.filter_tests_matrix(SAMPLE_RUNNERS, result.backends), [])

    def test_ascend_only_changes_skip_non_ascend_backends(self):
        # Mirrors PR #4945 plus Ascend tests, templates, and USE_ASCEND-gated C++.
        result = router.select_backends(
            [
                "examples/ascend/flash_attention/core.py",
                "examples/ascend/flash_attention/example_mha.py",
                "examples/ascend/flash_attention/test_mha.py",
                "testing/ascend/language/pto/test_pto_vmi_memory_access.py",
                "src/tl_templates/ascend/reduce.h",
                "src/ascend/transform/insert_sync.cc",
                "src/ascend/codegen/codegen_pto.cc",
                "src/ascend/op/gemm.cc",
                "src/ascend/layout/pto_parallel_layout.cc",
            ]
        )
        self.assertEqual(result.backends, frozenset({"ascend"}))
        self.assertEqual(router.filter_tests_matrix(SAMPLE_RUNNERS, result.backends), [])

    def test_rocm_only_changes_select_only_rocm(self):
        result = router.select_backends(
            [
                "src/rocm/codegen/codegen_hip.cc",
                "src/rocm/op/gemm.cc",
                "src/tl_templates/hip/hip_fp8.h",
                "testing/python/amd/test_tilelang_hip_broadcast_codegen.py",
                "examples/amd/example_amd_flash_attn_fwd.py",
                "requirements-test-rocm.txt",
            ]
        )
        self.assertEqual(result.backends, frozenset({"rocm"}))
        filtered = router.filter_tests_matrix(SAMPLE_RUNNERS, result.backends)
        self.assertEqual([r["name"] for r in filtered], ["self-hosted-amd-gfx942"])

    def test_examples_amd_pytest_file_also_triggers_cuda_and_cutedsl(self):
        result = router.select_backends(["examples/amd/test_example_amd.py"])
        self.assertEqual(result.backends, frozenset({"rocm", "cuda", "cutedsl"}))

    def test_cuda_and_cutedsl_granularity(self):
        cuda_only = router.select_backends(
            [
                "src/tl_templates/cuda/gemm.h",
                "src/cuda/codegen/codegen_cuda.cc",
                "requirements-test-cuda.txt",
            ]
        )
        self.assertEqual(cuda_only.backends, frozenset({"cuda"}))

        cutedsl_only = router.select_backends(
            [
                "src/cuda/codegen/codegen_cutedsl.cc",
                "src/cuda/codegen/rt_mod_cutedsl.cc",
                "requirements-test-cutedsl.txt",
            ]
        )
        self.assertEqual(cutedsl_only.backends, frozenset({"cutedsl"}))
        self.assertEqual(router.filter_tests_matrix(SAMPLE_RUNNERS, cutedsl_only.backends), [])

        cuda_shared = router.select_backends(
            [
                "src/cuda/codegen/ptx.cc",
                "src/cuda/op/gemm.cc",
                "src/cuda/transform/lower_hopper_intrin.cc",
                "testing/python/cuda/test_cuda_fma_fmul.py",
                "examples/flash_attention/example_mha_fwd_bshd.py",
            ]
        )
        self.assertEqual(cuda_shared.backends, frozenset({"cuda", "cutedsl"}))

    def test_portable_examples_include_rocm(self):
        for path in (
            "examples/seer_attention/test_block_sparse_attn_tilelang.py",
            "examples/topk/test_topk_tilelang.py",
            "examples/deepseek_v32/test_tilelang_example_deepseek_v32.py",
            "examples/grouped_gemm/test_example_grouped_gemm.py",
            "examples/conftest.py",
            "examples/common/utils.py",
        ):
            with self.subTest(path=path):
                result = router.select_backends([path])
                self.assertEqual(result.backends, frozenset({"cuda", "cutedsl", "rocm"}))

    def test_metal_only_changes_select_only_metal(self):
        result = router.select_backends(
            [
                "src/metal/codegen/rt_mod_metal.cc",
                "testing/python/metal/test_metal_codegen.py",
                "requirements-test-metal.txt",
            ]
        )
        self.assertEqual(result.backends, frozenset({"metal"}))
        filtered = router.filter_tests_matrix(SAMPLE_RUNNERS, result.backends)
        self.assertEqual([r["name"] for r in filtered], ["macos-latest"])

    def test_multi_backend_pr_takes_union(self):
        result = router.select_backends(
            [
                "examples/ascend/flash_attention/core.py",
                "src/rocm/codegen/codegen_hip.cc",
            ]
        )
        self.assertEqual(result.backends, frozenset({"ascend", "rocm"}))

    def test_shared_core_and_eager_python_packages_fail_open(self):
        for path in (
            "src/transform/lower_tile_op.cc",
            "src/op/gemm.cc",
            "src/ascend/ir.cc",
            "src/ascend/target_utils.h",
            "src/ascend/layout/ascend_layouts.cc",
            "src/rocm/op/builtin.cc",
            "src/rocm/codegen/intrin_rule_hip.cc",
            "src/cuda/op/copy_analysis.cc",
            "src/cuda/stubs/cuda.h",
            "src/cuda/stubs/vendor/cuda.h",
            "src/metal/codegen/codegen_metal.cc",
            "src/metal/op/gemm.cc",
            "src/metal/op/utils.h",
            "tilelang/ascend/language/vmi.py",
            "tilelang/rocm/intrinsics/mfma_macro_generator.py",
            "CMakeLists.txt",
            "pyproject.toml",
            "requirements-test.txt",
            "testing/python/language/test_tilelang_language_dialect.py",
            ".github/workflows/ci.yml",
            "maint/scripts/ci_select_jobs.py",
        ):
            with self.subTest(path=path):
                result = router.select_backends([path])
                self.assertEqual(result.backends, router.ALL_BACKENDS)

    def test_non_pr_events_labels_and_missing_diff_fail_open(self):
        self.assertEqual(
            router.select_backends(["examples/ascend/flash_attention/core.py"], event_name="workflow_dispatch").backends,
            router.ALL_BACKENDS,
        )
        self.assertEqual(
            router.select_backends(["examples/ascend/flash_attention/core.py"], labels=["ascend", "ci:run-all"]).backends,
            router.ALL_BACKENDS,
        )
        self.assertEqual(
            router.select_backends(None, event_name="pull_request").backends,
            router.ALL_BACKENDS,
        )

    def test_cli_writes_github_outputs_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "github_output.txt"
            summary_path = Path(tmp) / "summary.md"
            rc = router.main(
                [
                    "--event-name",
                    "pull_request",
                    "--files",
                    "examples/ascend/flash_attention/core.py",
                    "--tests-runners-json",
                    json.dumps(SAMPLE_RUNNERS),
                    "--github-output",
                    str(out_path),
                    "--github-step-summary",
                    str(summary_path),
                ]
            )
            self.assertEqual(rc, 0)
            outputs = dict(line.split("=", 1) for line in out_path.read_text(encoding="utf-8").splitlines())
            self.assertEqual(outputs["run_tests"], "true")
            self.assertEqual(outputs["run_ascend"], "true")
            self.assertEqual(outputs["run_cuda"], "false")
            self.assertEqual(outputs["run_cutedsl"], "false")
            self.assertEqual(outputs["run_rocm"], "false")
            self.assertEqual(outputs["run_metal"], "false")
            self.assertEqual(outputs["run_tests_matrix"], "false")
            self.assertEqual(outputs["tests_matrix"], "[]")
            summary = summary_path.read_text(encoding="utf-8")
            self.assertIn("CI Backend Job Selection", summary)
            self.assertIn("examples/ascend/flash_attention/core.py", summary)


class RepositoryInvariantsTest(unittest.TestCase):
    """Guard against drift between CMake / C++ includes / ci.yml and router rules."""

    def test_cmake_always_srcs_route_to_all_backends(self):
        always_block_re = re.compile(r"file\(GLOB\s+TILE_LANG_[A-Z]+_ALWAYS_SRCS\s+(.*?)\)", re.DOTALL)
        for backend in ("ascend", "rocm", "cuda", "metal"):
            cmake_path = REPO_ROOT / "src" / backend / "CMakeLists.txt"
            self.assertEqual(
                router.select_backends([f"src/{backend}/CMakeLists.txt"]).backends,
                router.ALL_BACKENDS,
            )
            text = cmake_path.read_text(encoding="utf-8")
            matches = always_block_re.findall(text)
            self.assertTrue(matches, f"Expected TILE_LANG_*_ALWAYS_SRCS block in {cmake_path}")
            for block in matches:
                for token in block.split():
                    if token.startswith("#"):
                        continue
                    has_glob = any(ch in token for ch in "*?[")
                    expanded = sorted(REPO_ROOT.glob(token))
                    if has_glob:
                        self.assertTrue(expanded, f"Glob pattern {token!r} in {cmake_path} matched no files")
                    candidates = [p.relative_to(REPO_ROOT).as_posix() for p in expanded] if expanded else [token]
                    for rel in candidates:
                        with self.subTest(always_src=rel):
                            self.assertEqual(
                                router.select_backends([rel]).backends,
                                router.ALL_BACKENDS,
                                f"{rel} is in TILE_LANG_*_ALWAYS_SRCS and must trigger all backends",
                            )
                        header = (REPO_ROOT / rel).with_suffix(".h")
                        if header.exists():
                            rel_h = header.relative_to(REPO_ROOT).as_posix()
                            with self.subTest(always_hdr=rel_h):
                                self.assertEqual(
                                    router.select_backends([rel_h]).backends,
                                    router.ALL_BACKENDS,
                                    f"{rel_h} pairs with an ALWAYS_SRCS file and must trigger all backends",
                                )

    def test_cross_backend_cpp_includes_are_covered(self):
        include_re = re.compile(r'^\s*#\s*include\s+"((ascend|rocm|cuda|metal)/[^"]+)"', re.MULTILINE)
        src_root = REPO_ROOT / "src"
        backend_dirs = {"ascend", "rocm", "cuda", "metal"}
        for path in src_root.rglob("*"):
            if not path.is_file() or path.suffix not in {".cc", ".cpp", ".h", ".hpp"}:
                continue
            rel = path.relative_to(REPO_ROOT).as_posix()
            parts = path.relative_to(src_root).parts
            includer_backend = parts[0] if parts and parts[0] in backend_dirs else None
            text = path.read_text(encoding="utf-8", errors="ignore")
            for inc, included_backend in include_re.findall(text):
                if includer_backend == included_backend:
                    continue
                target = f"src/{inc}"
                if not (REPO_ROOT / target).exists():
                    continue
                with self.subTest(includer=rel, included=target):
                    selected = router.select_backends([target]).backends
                    if includer_backend is None:
                        self.assertEqual(
                            selected,
                            router.ALL_BACKENDS,
                            f"{target} is included by shared file {rel} and must trigger all backends",
                        )
                    else:
                        self.assertIn(
                            includer_backend,
                            selected,
                            f"{target} is included by {rel} and must trigger {includer_backend}",
                        )

    def test_ci_yml_runners_json_and_rocm_examples_in_sync(self):
        ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

        # Verify TESTS_RUNNERS_JSON embedded in ci.yml parses cleanly.
        ci_lines = ci_text.splitlines()
        block_lines: list[str] = []
        key_indent: int | None = None
        for line in ci_lines:
            if key_indent is None:
                if line.lstrip(" ").startswith("TESTS_RUNNERS_JSON:"):
                    key_indent = len(line) - len(line.lstrip(" "))
                continue
            if line.strip() == "":
                block_lines.append("")
                continue
            indent = len(line) - len(line.lstrip(" "))
            if indent <= key_indent:
                break
            block_lines.append(line)
        self.assertTrue(block_lines, "TESTS_RUNNERS_JSON block not found in .github/workflows/ci.yml")
        min_indent = min(len(line) - len(line.lstrip(" ")) for line in block_lines if line.strip())
        json_text = "\n".join(line[min_indent:] for line in block_lines)
        runners = json.loads(json_text)
        self.assertEqual({r["backend"] for r in runners}, {"cuda", "rocm", "metal"})
        self.assertEqual(len(router.filter_tests_matrix(runners, router.ALL_BACKENDS)), 3)

        # Verify every ROCm portable example referenced in ci.yml routes to include 'rocm'.
        rocm_section_match = re.search(
            r"Run portable examples with Python.*?(?=\n\s+- name:)",
            ci_text,
            re.DOTALL,
        )
        self.assertIsNotNone(rocm_section_match, "ROCm portable examples step not found in ci.yml")
        rocm_examples = re.findall(r"\.\./(examples/[^\s:]+)", rocm_section_match.group(0))
        self.assertTrue(rocm_examples, "Expected ../examples/... paths in ROCm portable examples step")
        for example_path in rocm_examples:
            with self.subTest(rocm_example=example_path):
                backends = router.select_backends([example_path]).backends
                self.assertIn("rocm", backends, f"{example_path} is run by ROCm CI and must trigger rocm")


if __name__ == "__main__":
    unittest.main()
