#!/usr/bin/env bash
# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.

# Shared disk hygiene and environment setup for persistent self-hosted CI runners.
#
# Usage:
#   bash .github/scripts/self-hosted-runner.sh setup
#   bash .github/scripts/self-hosted-runner.sh prune-uv
#   bash .github/scripts/self-hosted-runner.sh cleanup [workspace_relpath...]

set -euo pipefail

prune_uv_cache() {
  if command -v uv >/dev/null 2>&1 && [[ -d "${UV_CACHE_DIR:-}" ]]; then
    # Local wheel builds (`tilelang==<ver>+git<sha>`) are unique per commit and
    # never reused across PRs; evict them under uv's cache lock while keeping
    # third-party wheels (torch, flash-attn, build deps) warm.
    uv cache clean tilelang || true
    uv cache prune || true
  fi
}

remove_under_root() {
  local root="$1"
  local target="$2"
  if [[ -z "${root}" || -z "${target}" ]]; then
    return 0
  fi
  case "${target}" in
    "${root}"/?*)
      if [[ -e "${target}" || -L "${target}" ]]; then
        chmod -R u+rwX "${target}" 2>/dev/null || true
        rm -rf "${target}" 2>/dev/null || true
      fi
      ;;
  esac
}

is_subtree_stale() {
  local target="$1"
  local stale_minutes="$2"
  # Treat unreadable/vanished paths or any entry modified within `stale_minutes`
  # anywhere in the subtree as active so concurrent jobs are never disturbed.
  local recent
  if ! recent="$(find "${target}" -mmin "-${stale_minutes}" -print -quit 2>/dev/null)"; then
    return 1
  fi
  [[ -z "${recent}" ]]
}

prune_stale_children() {
  local root="$1"
  local stale_minutes="$2"
  shift 2
  if [[ -z "${root}" || ! -d "${root}" ]]; then
    return 0
  fi

  local entry
  while IFS= read -r -d '' entry; do
    if is_subtree_stale "${entry}" "${stale_minutes}"; then
      remove_under_root "${root}" "${entry}"
    fi
  done < <(find "${root}" -mindepth 1 -maxdepth 1 "$@" -print0 2>/dev/null || true)
}

cmd_setup() {
  : "${RUNNER_TOOL_CACHE:?RUNNER_TOOL_CACHE must be set}"
  : "${RUNNER_TEMP:?RUNNER_TEMP must be set}"
  : "${GITHUB_WORKSPACE:?GITHUB_WORKSPACE must be set}"
  : "${GITHUB_ENV:?GITHUB_ENV must be set}"

  # Share one persistent package/compiler cache root across workflows on the
  # runner so wheels and ccache objects stay warm without duplicating multi-GB
  # caches per workflow name.
  local xdg_cache_home="${RUNNER_TOOL_CACHE}/.ci-cache-CI"
  local pip_cache_dir="${xdg_cache_home}/pip"
  local uv_cache_dir="${xdg_cache_home}/uv"
  local pre_commit_home="${pip_cache_dir}/.pre-commit"
  mkdir -p "${pip_cache_dir}" "${uv_cache_dir}" "${pre_commit_home}"

  # Isolate all per-job temporary files and JIT/kernel caches under RUNNER_TEMP.
  # Every PR build produces a unique `<version>_git<sha>` namespace, so caching
  # kernels in ~/.tilelang/cache or ~/.triton/cache never hits across PRs and
  # otherwise leaks gigabytes until the persistent runner runs out of disk space.
  local tmpdir_path="${RUNNER_TEMP}/tmp"
  local tilelang_cache_dir="${RUNNER_TEMP}/tilelang-cache"
  local triton_cache_dir="${RUNNER_TEMP}/triton-cache"
  local torchinductor_cache_dir="${RUNNER_TEMP}/torchinductor-cache"
  mkdir -p \
    "${tmpdir_path}" \
    "${tilelang_cache_dir}" \
    "${triton_cache_dir}" \
    "${torchinductor_cache_dir}"

  {
    echo "XDG_CACHE_HOME=${xdg_cache_home}"
    echo "PIP_CACHE_DIR=${pip_cache_dir}"
    echo "UV_CACHE_DIR=${uv_cache_dir}"
    echo "PRE_COMMIT_HOME=${pre_commit_home}"
    echo "TMPDIR=${tmpdir_path}"
    echo "TILELANG_CACHE_DIR=${tilelang_cache_dir}"
    echo "TRITON_CACHE_DIR=${triton_cache_dir}"
    echo "TORCHINDUCTOR_CACHE_DIR=${torchinductor_cache_dir}"
  } | tee -a "${GITHUB_ENV}"

  # Keep a copy of this script in RUNNER_TEMP so post-job cleanup still works
  # when a workflow checks out another git ref mid-job (e.g. baseline `main`).
  local self_path
  self_path="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
  if [[ "${self_path}" != "${RUNNER_TEMP}/self-hosted-runner.sh" ]]; then
    cp -f "${self_path}" "${RUNNER_TEMP}/self-hosted-runner.sh"
    chmod +x "${RUNNER_TEMP}/self-hosted-runner.sh"
  fi

  echo "Disk usage before pruning stale legacy caches:"
  df -h "${GITHUB_WORKSPACE}" "${RUNNER_TEMP}" "${HOME:-/}" || true

  # Reclaim legacy caches leaked onto persistent host paths before per-job
  # isolation. Require the entire subtree to have no modifications within
  # 240 min (2x the 120-min CI job timeout), since deep writes do not update
  # the top-level directory's mtime.
  local stale_minutes=240
  prune_stale_children "${RUNNER_TOOL_CACHE}" "${stale_minutes}" \
    -type d -name '.ci-cache-*' ! -name '.ci-cache-CI'

  if [[ -n "${HOME:-}" && -d "${HOME}/.tilelang/cache" ]]; then
    prune_stale_children "${HOME}/.tilelang/cache/torch_extension" "${stale_minutes}"
    rmdir "${HOME}/.tilelang/cache/torch_extension" 2>/dev/null || true
    prune_stale_children "${HOME}/.tilelang/cache" "${stale_minutes}" \
      ! -name 'torch_extension'
  fi

  if [[ -n "${HOME:-}" ]]; then
    prune_stale_children "${HOME}/.triton/cache" "${stale_minutes}"
  fi

  local runner_user="${USER:-$(id -un 2>/dev/null || true)}"
  if [[ -n "${runner_user}" ]]; then
    prune_stale_children "/tmp/torchinductor_${runner_user}" "${stale_minutes}"
  fi

  echo "Disk usage after pruning stale legacy caches:"
  df -h "${GITHUB_WORKSPACE}" "${RUNNER_TEMP}" "${HOME:-/}" || true
}

cmd_cleanup() {
  if [[ -n "${RUNNER_TEMP:-}" && -d "${RUNNER_TEMP}" ]]; then
    remove_under_root "${RUNNER_TEMP}" "${TMPDIR:-}"
    remove_under_root "${RUNNER_TEMP}" "${TILELANG_CACHE_DIR:-}"
    remove_under_root "${RUNNER_TEMP}" "${TRITON_CACHE_DIR:-}"
    remove_under_root "${RUNNER_TEMP}" "${TORCHINDUCTOR_CACHE_DIR:-}"
  fi

  if [[ -n "${GITHUB_WORKSPACE:-}" && -d "${GITHUB_WORKSPACE}" ]]; then
    for relpath in "$@"; do
      if [[ -z "${relpath}" || "${relpath}" == "." || "${relpath}" == /* || "${relpath}" == *".."* ]]; then
        echo "::warning::Skipping unsafe workspace cleanup path: '${relpath}'"
        continue
      fi
      remove_under_root "${GITHUB_WORKSPACE}" "${GITHUB_WORKSPACE}/${relpath}"
    done
  fi

  prune_uv_cache

  if [[ -n "${GITHUB_WORKSPACE:-}" && -d "${GITHUB_WORKSPACE}" ]]; then
    echo "Disk usage after job cleanup:"
    df -h "${GITHUB_WORKSPACE}" || true
  fi
}

subcommand="${1:-}"
shift || true

case "${subcommand}" in
  setup)
    cmd_setup "$@"
    ;;
  prune-uv)
    prune_uv_cache
    ;;
  cleanup)
    cmd_cleanup "$@"
    ;;
  *)
    echo "Unknown subcommand: '${subcommand}' (expected: setup | prune-uv | cleanup)" >&2
    exit 2
    ;;
esac
