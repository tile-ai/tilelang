"""Select backend CI jobs from the files changed in a pull request.

The router is intentionally conservative (fail-open):
- Non-PR events (such as ``workflow_dispatch``), PRs labeled ``ci:run-all``,
  unresolvable diffs, and any file outside a strictly isolated backend or
  documentation rule select all backends.
- Files that are compiled unconditionally across backends (``*_ALWAYS_SRCS``
  in ``src/<backend>/CMakeLists.txt`` and any backend headers included from
  shared ``src/``) as well as Python packages under ``tilelang/`` (which
  ``tilelang/__init__.py`` imports eagerly on every backend) always trigger
  all backends.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import PurePosixPath
import subprocess
import sys
from collections.abc import Iterable, Sequence

ALL_BACKENDS: frozenset[str] = frozenset({"cuda", "cutedsl", "rocm", "metal", "ascend"})
BACKEND_ORDER: tuple[str, ...] = ("cuda", "cutedsl", "rocm", "metal", "ascend")
FORCE_ALL_LABELS: frozenset[str] = frozenset({"ci:run-all"})

# Files that never affect backend build or test jobs run by .github/workflows/ci.yml.
SKIP_EXACT_PATHS: frozenset[str] = frozenset(
    {
        "CODE_OF_CONDUCT.md",
        "LICENSE",
        "THIRDPARTYNOTICES.txt",
        ".github/PULL_REQUEST_TEMPLATE.md",
        ".github/dependabot.yml",
        ".github/workflows/dist.yml",
        ".github/workflows/pr-regression-test-bot.yml",
        ".github/workflows/pr-reminder-bot.yml",
        ".github/workflows/publish-docs.yml",
    }
)

SKIP_PREFIXES: tuple[str, ...] = (
    "docs/",
    "images/",
    ".agents/",
    ".github/ISSUE_TEMPLATE/",
    ".github/scripts/",
)

# Backend source files compiled unconditionally across all backends (see
# TILE_LANG_*_ALWAYS_SRCS in src/<backend>/CMakeLists.txt) or included from
# shared src/ headers/sources. Keep these in sync with CMakeLists.txt;
# maint/scripts/test_ci_select_jobs.py enforces this invariant.
ALWAYS_COMPILED_BACKEND_FILES: frozenset[str] = frozenset(
    {
        # Ascend
        "src/ascend/CMakeLists.txt",
        "src/ascend/ir.cc",
        "src/ascend/ir.h",
        "src/ascend/layout/ascend_layouts.cc",
        "src/ascend/layout/ascend_layouts.h",
        "src/ascend/target_utils.cc",
        "src/ascend/target_utils.h",
        # ROCm
        "src/rocm/CMakeLists.txt",
        "src/rocm/codegen/intrin_rule_hip.cc",
        "src/rocm/op/builtin.cc",
        "src/rocm/op/builtin.h",
        "src/rocm/target_utils.cc",
        "src/rocm/target_utils.h",
        # CUDA (also includes stubs/cuda.h + vendor headers via src/op/utils.h)
        "src/cuda/CMakeLists.txt",
        "src/cuda/codegen/intrin_rule_cuda.cc",
        "src/cuda/op/builtin.cc",
        "src/cuda/op/builtin.h",
        "src/cuda/op/copy_analysis.cc",
        "src/cuda/op/copy_analysis.h",
        "src/cuda/target_utils.cc",
        "src/cuda/target_utils.h",
        "src/cuda/transform/lower_ptx_async_copy.cc",
        "src/cuda/transform/lower_ptx_async_copy.h",
        "src/cuda/transform/ptx_async_copy_injector.cc",
        "src/cuda/transform/ptx_async_copy_injector.h",
        # Metal (all src/metal files except rt_mod_metal.cc are ALWAYS_SRCS)
        "src/metal/CMakeLists.txt",
        "src/metal/target_utils.cc",
        "src/metal/target_utils.h",
    }
)

# Examples explicitly executed by the ROCm job in .github/workflows/ci.yml in
# addition to CUDA / CuTeDSL.
ROCM_PORTABLE_EXAMPLE_PREFIXES: tuple[str, ...] = (
    "examples/seer_attention/",
    "examples/topk/",
    "examples/deepseek_v32/",
    "examples/grouped_gemm/",
)

SHARED_EXAMPLE_PATHS: frozenset[str] = frozenset(
    {
        "examples/conftest.py",
        "examples/pytest.ini",
    }
)


@dataclass(frozen=True)
class SelectionResult:
    backends: frozenset[str]
    reason: str
    changed_files: tuple[str, ...]
    per_backend_triggers: dict[str, list[str]]
    unmatched_files: list[str]
    skipped_files: list[str]


def normalize_path(path: str) -> str:
    """Normalize a repository-relative POSIX path."""
    cleaned = path.strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned


def _is_pytest_collected_file(path: str) -> bool:
    name = PurePosixPath(path).name
    return name == "conftest.py" or (name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py")))


def classify_path(raw_path: str) -> tuple[frozenset[str], bool]:
    """Return ``(backends, matched_rule)`` for a single repo-relative path.

    ``matched_rule`` is ``False`` when the path fell through to the conservative
    fail-open default (all backends).
    """
    path = normalize_path(raw_path)
    if not path:
        return frozenset(), True

    # 1. Documentation and non-CI metadata/workflows.
    if path.endswith((".md", ".rst")) or path in SKIP_EXACT_PATHS or path.startswith(SKIP_PREFIXES):
        return frozenset(), True

    # 2. Backend-specific test requirements files.
    if path == "requirements-test-cuda.txt":
        return frozenset({"cuda"}), True
    if path == "requirements-test-cutedsl.txt":
        return frozenset({"cutedsl"}), True
    if path == "requirements-test-rocm.txt":
        return frozenset({"rocm"}), True
    if path == "requirements-test-metal.txt":
        return frozenset({"metal"}), True

    # 3. Always-compiled / cross-included backend C++ files must run all backends.
    if path in ALWAYS_COMPILED_BACKEND_FILES or path.startswith("src/cuda/stubs/"):
        return ALL_BACKENDS, False

    # 4. Ascend-only paths (never built or collected by CUDA / CuTeDSL / ROCm / Metal).
    if path.startswith(("examples/ascend/", "testing/ascend/", "src/tl_templates/ascend/", "src/ascend/")):
        return frozenset({"ascend"}), True

    # 5. ROCm-only paths.
    if path.startswith(("testing/python/amd/", "src/tl_templates/hip/", "src/rocm/")):
        return frozenset({"rocm"}), True
    if path.startswith("examples/amd/"):
        # CUDA and CuTeDSL run `pytest ../examples` without ignoring examples/amd.
        if _is_pytest_collected_file(path):
            return frozenset({"rocm", "cuda", "cutedsl"}), True
        return frozenset({"rocm"}), True

    # 6. CUDA / CuTeDSL-only paths.
    if path.startswith("src/tl_templates/cuda/"):
        return frozenset({"cuda"}), True
    if path in (
        "src/cuda/codegen/codegen_cuda.cc",
        "src/cuda/codegen/codegen_cuda.h",
        "src/cuda/codegen/rt_mod_cuda.cc",
    ):
        return frozenset({"cuda"}), True
    if path in (
        "src/cuda/codegen/codegen_cutedsl.cc",
        "src/cuda/codegen/codegen_cutedsl.h",
        "src/cuda/codegen/rt_mod_cutedsl.cc",
    ):
        return frozenset({"cutedsl"}), True
    if path.startswith(("testing/python/cuda/", "src/cuda/")):
        return frozenset({"cuda", "cutedsl"}), True

    # 7. Metal-only paths (only rt_mod_metal.cc is gated by USE_METAL && APPLE).
    if path == "src/metal/codegen/rt_mod_metal.cc" or path.startswith("testing/python/metal/"):
        return frozenset({"metal"}), True

    # 8. Remaining examples/ (Ascend and AMD already handled above).
    if path.startswith("examples/"):
        if path in SHARED_EXAMPLE_PATHS or path.startswith("examples/common/") or path.startswith(ROCM_PORTABLE_EXAMPLE_PREFIXES):
            return frozenset({"cuda", "cutedsl", "rocm"}), True
        return frozenset({"cuda", "cutedsl"}), True

    # 9. Fail open: shared C++ sources, tilelang/** Python package (imported
    # eagerly across all backends), build config, CI workflow, or unknown paths.
    return ALL_BACKENDS, False


def select_backends(
    changed_files: Sequence[str] | None,
    *,
    event_name: str = "pull_request",
    labels: Iterable[str] = (),
    force_all: bool = False,
) -> SelectionResult:
    """Compute enabled backends and human-readable attribution."""
    label_set = {label.strip() for label in labels if label.strip()}
    per_backend_triggers: dict[str, list[str]] = {b: [] for b in BACKEND_ORDER}

    if force_all:
        return SelectionResult(ALL_BACKENDS, "forced via --force-all", tuple(changed_files or ()), per_backend_triggers, [], [])

    if event_name != "pull_request":
        return SelectionResult(
            ALL_BACKENDS,
            f"non-pull_request event ({event_name or 'unknown'})",
            tuple(changed_files or ()),
            per_backend_triggers,
            [],
            [],
        )

    matched_force_labels = sorted(label_set & FORCE_ALL_LABELS)
    if matched_force_labels:
        return SelectionResult(
            ALL_BACKENDS,
            f"PR label override ({', '.join(matched_force_labels)})",
            tuple(changed_files or ()),
            per_backend_triggers,
            [],
            [],
        )

    if changed_files is None:
        return SelectionResult(ALL_BACKENDS, "diff unavailable (fail-open)", (), per_backend_triggers, [], [])

    normalized = tuple(normalize_path(p) for p in changed_files if normalize_path(p))
    selected: set[str] = set()
    unmatched: list[str] = []
    skipped: list[str] = []

    for path in normalized:
        backends, matched_rule = classify_path(path)
        if not backends:
            skipped.append(path)
            continue
        selected |= backends
        if not matched_rule:
            unmatched.append(path)
        for backend in BACKEND_ORDER:
            if backend in backends:
                per_backend_triggers[backend].append(path)

    if not selected:
        reason = "only documentation / non-CI files changed"
    elif unmatched:
        reason = f"shared or core files changed ({len(unmatched)} file(s))"
    else:
        enabled = ", ".join(b for b in BACKEND_ORDER if b in selected)
        reason = f"backend-scoped changes ({enabled})"

    return SelectionResult(
        backends=frozenset(selected),
        reason=reason,
        changed_files=normalized,
        per_backend_triggers=per_backend_triggers,
        unmatched_files=unmatched,
        skipped_files=skipped,
    )


def filter_tests_matrix(runners: Sequence[dict], selected_backends: frozenset[str]) -> list[dict]:
    """Filter ci.yml ``tests`` runner matrix entries by selected backend keys."""
    filtered: list[dict] = []
    for entry in runners:
        backend = entry.get("backend")
        if backend not in ALL_BACKENDS:
            raise ValueError(f"Unknown backend key in runner matrix: {backend!r}")
        if backend in selected_backends:
            filtered.append({k: v for k, v in entry.items() if k != "backend"})
    return filtered


def get_changed_files_from_git(base_sha: str, head_sha: str, cwd: str | None = None) -> list[str] | None:
    """Return changed repo-relative paths via ``git diff --name-only --no-renames``."""
    if not base_sha or not head_sha:
        return None
    proc = subprocess.run(
        ["git", "-c", "core.quotepath=false", "diff", "--name-only", "--no-renames", f"{base_sha}...{head_sha}"],
        cwd=cwd,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        print(f"::warning::Failed to compute git diff ({base_sha}...{head_sha}): {proc.stderr.strip()}", file=sys.stderr)
        return None
    return [line for line in proc.stdout.splitlines() if line.strip()]


def resolve_pr_labels(
    event_name: str,
    fallback_labels_json: str,
    repo: str,
    pr_number: str,
) -> list[str]:
    """Fetch fresh PR labels via ``gh api`` when available, falling back to event payload."""
    if event_name == "pull_request" and repo and pr_number and os.environ.get("GITHUB_TOKEN"):
        try:
            proc = subprocess.run(
                ["gh", "api", f"/repos/{repo}/pulls/{pr_number}", "--jq", "[.labels[].name]"],
                text=True,
                capture_output=True,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                parsed = json.loads(proc.stdout)
                if isinstance(parsed, list):
                    return [str(item) for item in parsed]
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
            pass

    if not fallback_labels_json:
        return []
    try:
        parsed = json.loads(fallback_labels_json)
    except json.JSONDecodeError:
        return []
    if isinstance(parsed, list):
        return [str(item) for item in parsed if item]
    return []


def format_step_summary(result: SelectionResult, tests_matrix: Sequence[dict]) -> str:
    """Render a compact Markdown summary for GitHub Actions ``GITHUB_STEP_SUMMARY``."""
    lines = [
        "### CI Backend Job Selection",
        "",
        f"- **Reason**: {result.reason}",
        f"- **Changed files**: {len(result.changed_files)}",
        "",
        "| Backend | Enabled | Sample triggers |",
        "| --- | --- | --- |",
    ]
    for backend in BACKEND_ORDER:
        enabled = backend in result.backends
        status = "yes" if enabled else "no (skipped)"
        triggers = result.per_backend_triggers.get(backend, [])
        if triggers:
            sample = ", ".join(f"`{p}`" for p in triggers[:3])
            if len(triggers) > 3:
                sample += f" (+{len(triggers) - 3} more)"
        elif enabled:
            sample = result.reason
        else:
            sample = "—"
        lines.append(f"| `{backend}` | {status} | {sample} |")

    runner_names = [str(r.get("name", "")) for r in tests_matrix]
    lines.append("")
    lines.append(f"- **`tests` matrix runners**: {', '.join(f'`{n}`' for n in runner_names) if runner_names else 'none (skipped)'}")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-name", default=os.environ.get("GITHUB_EVENT_NAME", "pull_request"))
    parser.add_argument("--base-sha", default=os.environ.get("BASE_SHA", ""))
    parser.add_argument("--head-sha", default=os.environ.get("HEAD_SHA", ""))
    parser.add_argument("--pr-labels-json", default=os.environ.get("PR_LABELS", "[]"))
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    parser.add_argument("--pr-number", default=os.environ.get("PR_NUMBER", ""))
    parser.add_argument("--tests-runners-json", default=os.environ.get("TESTS_RUNNERS_JSON", "[]"))
    parser.add_argument("--files", nargs="*", help="Explicit changed file list (skips git diff)")
    parser.add_argument("--force-all", action="store_true")
    parser.add_argument("--github-output", default=os.environ.get("GITHUB_OUTPUT", ""))
    parser.add_argument("--github-step-summary", default=os.environ.get("GITHUB_STEP_SUMMARY", ""))
    args = parser.parse_args(argv)

    labels = resolve_pr_labels(args.event_name, args.pr_labels_json, args.repo, args.pr_number)
    if args.files is not None:
        changed_files: list[str] | None = list(args.files)
    elif args.event_name == "pull_request":
        changed_files = get_changed_files_from_git(args.base_sha, args.head_sha)
    else:
        changed_files = None

    result = select_backends(
        changed_files,
        event_name=args.event_name,
        labels=labels,
        force_all=args.force_all,
    )

    runners = json.loads(args.tests_runners_json) if args.tests_runners_json else []
    tests_matrix = filter_tests_matrix(runners, result.backends)
    tests_matrix_json = json.dumps(tests_matrix, separators=(",", ":"))

    outputs = {
        "run_tests": "true" if result.backends else "false",
        "run_cuda": "true" if "cuda" in result.backends else "false",
        "run_cutedsl": "true" if "cutedsl" in result.backends else "false",
        "run_rocm": "true" if "rocm" in result.backends else "false",
        "run_metal": "true" if "metal" in result.backends else "false",
        "run_ascend": "true" if "ascend" in result.backends else "false",
        "run_tests_matrix": "true" if tests_matrix else "false",
        "tests_matrix": tests_matrix_json,
    }

    if args.github_output:
        with open(args.github_output, "a", encoding="utf-8") as fh:
            for key, value in outputs.items():
                fh.write(f"{key}={value}\n")

    summary = format_step_summary(result, tests_matrix)
    print(summary)
    if args.github_step_summary:
        with open(args.github_step_summary, "a", encoding="utf-8") as fh:
            fh.write(summary)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
