#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information
#
# run-clang-format.sh — Apply clang-format to all NCCL source files.
#
# The default is reformatting src/**.
# Clang-format will ignore any path listed in the top-level .clang-format-ignore file.
#
# Usage:
#   ./run-clang-format.sh [path]            # Apply formatting in-place
#   ./run-clang-format.sh --list [path]     # List files that would be reformatted, plus files ignored via .clang-format-ignore
#   ./run-clang-format.sh --diff [path]     # Show unified diff of changes without applying

set -euo pipefail

CLANG_FORMAT_VERSION=22.1.8

usage() {
  echo "Usage: $0 [--list | --diff] [path]" >&2
}

# ---------------------------------------------------------------------------
# Parse arguments
# ---------------------------------------------------------------------------
MODE=""
TARGET_PATH="$PWD/src"
TARGET_SET=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --list | --diff)
      if [[ -n "$MODE" ]]; then
        usage
        exit 1
      fi
      MODE="$1"
      ;;
    -h | --help)
      usage
      exit 0
      ;;
    --*)
      usage
      exit 1
      ;;
    *)
      if [[ "$TARGET_SET" -eq 1 ]]; then
        usage
        exit 1
      fi
      TARGET_PATH="$1"
      TARGET_SET=1
      ;;
  esac
  shift
done

# ---------------------------------------------------------------------------
# Locate clang-format and verify version
# ---------------------------------------------------------------------------
has_required_version() {
  local version
  local version_pattern='version[[:space:]]+([^[:space:]]+)'
  version=$("$1" --version 2>/dev/null) &&
    [[ "$version" =~ $version_pattern ]] &&
    [[ "${BASH_REMATCH[1]}" == "$CLANG_FORMAT_VERSION" ]]
}

has_pinned_checksum() {
  [[ -x "$1" ]] || return 1
  local checksum
  if command -v sha256sum >/dev/null 2>&1; then
    checksum=$(sha256sum < "$1") || return 1
  else
    checksum=$(shasum -a 256 < "$1") || return 1
  fi

  # SHA-256 of clang_format/data/bin/clang-format from the Linux and macOS
  # wheels on PyPI for 22.1.8. Update these when bumping the version.
  case "${checksum%% *}" in
    153317ecc457570c2c58d13dfe210b89ff50849899fa4a9216f9c87982671139|\
    8d63a446111f4cb12c73794f33cb5693fc2cfb11ac0a3b94a55e2cd704f0868e|\
    ec57e5ad61be86e094adc04a74f69b7fac0e98555ee5cf0ab0fe8954a5022316|\
    1a24c0a036433fc59214b34eaa56481e2f42d415e319f46c3e8f57a5b956a299|\
    4359bcd6ec68ad9fb6db9df8ad496656ddf90df54512acb1e52eb4492a3949bf|\
    5deafba271a0b28e72d30f2cdc6ddddc63f60d6eaaf32ebf4c99418ff3d38d43|\
    fe1bf9c31fc1ea3b16e6c805a9c9182b6e0c8d24898d36b0ba94cfb787ad1a59|\
    5d22c098b501a3bc281eb39ed17fa45f596a22be5eb1cef641508c1aeedac7fc|\
    c2915de7922d5768dc98d5ad698533d36ac5ac4d9215ebc13f4cd8aff4af20ca|\
    b62a164de75db0b426cd130c9fa3922397a48c0bb254c177768e68f12033a7af|\
    a1ee471bfaa381608afec613b7de3cc9ff7576bc273e09ceb4a5c8bf6a4516d4|\
    361be3d979990a6fea8c91a318f1c1415f0170a0cc8befc68050f9b162adcea6|\
    07c5dfb8e0697719689eb6d19d511bd73dd21aff42201259c0f2b2d69e038c3a|\
    f785c5a83da3bee90c885f8d61873bf420fe2aab288a819bcbcf2798ef579d84) return 0 ;;
    *) return 1 ;;
  esac
}

install_clang_format() (
  if ! python3 -m pip --version >/dev/null 2>&1; then
    echo "ERROR: Install Python 3 with pip or set CLANG_FORMAT to a clang-format $CLANG_FORMAT_VERSION binary." >&2
    return 1
  fi

  echo "Installing clang-format $CLANG_FORMAT_VERSION in $install_dir..." >&2
  local staging_dir
  mkdir -p "$install_dir" &&
    staging_dir=$(mktemp -d "$install_dir/.install.XXXXXX") || return 1
  trap 'rm -rf "$staging_dir"' EXIT
  # Pin the PyPI Linux and macOS wheels before pip extracts them.
  python3 -m pip install --disable-pip-version-check --no-cache-dir --no-deps \
    --only-binary=:all: --target "$staging_dir" --require-hashes \
    -r /dev/stdin >&2 <<EOF || return 1
clang-format==$CLANG_FORMAT_VERSION \\
    --hash=sha256:fc2ac5bd0ea41af49968fb69426207806d5f7016cb8f4bfbd44f4f1ffe8d53f2 \\
    --hash=sha256:d1147107222c0dda3e4869e9e8c4a79f9ed1de83819e5274de42b82adf3d2129 \\
    --hash=sha256:48c3b8dcfe9d4e964ced0e744e0f1f8ddc711bce92e50f6cab21e10f54857d08 \\
    --hash=sha256:07312f8a74bda89b6ce32fae46c589cd7bb210a5d3fb2829a70e28ff449f5b80 \\
    --hash=sha256:c6d7382dd728431c0cecf3c7db6ac0904e162c7c18889696ab8dc0630ff9349b \\
    --hash=sha256:7763ce0f45b5ff0b5ca7a830d6061ce431dcb644211f9b2bb483bfa66d6c78ca \\
    --hash=sha256:b00cff6bfd1f1686f073a4fdf1cb937dbd58bf7510c659477805c03afdea0816 \\
    --hash=sha256:396f66b2237131ae7c5c9a9c34d50b1b9bee60ec6754e8b0dcb943850c747aa6 \\
    --hash=sha256:02ff8ad2e6a60554cc6b9b34310f71adb04da39e94302e08e3a655b77e4dd31c \\
    --hash=sha256:8fc6139349a64f82d24396c815f5584f56da8912482dceadd9e5d7a3f8c17d6c \\
    --hash=sha256:65df71f1eab12de161b9059483be55cb72490ec7fc7ca4915b5de49722a76a46 \\
    --hash=sha256:0223471f781647d476ce0e09a0512521043343313e42932d900f97a15eacb510 \\
    --hash=sha256:41e00922840376f8d1239db8fb5bc6b1d313bd09752344a85b0f8071112e5c7e \\
    --hash=sha256:734d22be5c9d3a72a841444817aae8168c8f4bdccb08de491f05673e42ec7304
EOF
  local binary="$staging_dir/clang_format/data/bin/clang-format"
  if ! has_pinned_checksum "$binary"; then
    echo "ERROR: Installed clang-format $CLANG_FORMAT_VERSION failed SHA-256 verification." >&2
    return 1
  fi
  has_required_version "$binary" && mv -f "$binary" "$CLANG_FORMAT"
)

if [[ -n "${CLANG_FORMAT:-}" || "${CI:-}" == true ]]; then
  CLANG_FORMAT="${CLANG_FORMAT:-clang-format}"
  if ! has_required_version "$CLANG_FORMAT"; then
    echo "ERROR: '$CLANG_FORMAT' must provide clang-format $CLANG_FORMAT_VERSION." >&2
    exit 2
  fi
else
  install_dir="$HOME/.local/clang-format-for-nccl/$CLANG_FORMAT_VERSION"
  CLANG_FORMAT="$install_dir/clang-format"
  if ! { has_pinned_checksum "$CLANG_FORMAT" && has_required_version "$CLANG_FORMAT"; } &&
    ! install_clang_format; then
    echo "ERROR: Could not install clang-format $CLANG_FORMAT_VERSION." >&2
    exit 2
  fi
fi

CLANG_FORMAT=$(type -P -- "$CLANG_FORMAT")
if [[ "$CLANG_FORMAT" != /* ]]; then
  CLANG_FORMAT="$PWD/${CLANG_FORMAT#./}"
fi
printf 'Using clang-format: %s\n' "$CLANG_FORMAT" >&2

# ---------------------------------------------------------------------------
# Collect files, excluding vendored directories
# Top-level .clang-format-ignore controls which files won't be reformatted
# ---------------------------------------------------------------------------
FILES=()
if [[ -f "$TARGET_PATH" ]]; then
  FILES+=("$TARGET_PATH")
elif [[ -d "$TARGET_PATH" ]]; then
  while IFS= read -r f; do
    FILES+=("$f")
  done < <(
    find "$TARGET_PATH" \
      -type f \
      \( -name '*.cc' -o -name '*.cu' -o -name '*.cuh' -o -name '*.h' \) \
      | sort
  )
else
  echo "ERROR: path not found: $TARGET_PATH" >&2
  exit 1
fi

if [[ ${#FILES[@]} -eq 0 ]]; then
  echo "No source files found under $TARGET_PATH." >&2
  exit 0
fi

# ---------------------------------------------------------------------------
# Process files
#
# A single pass classifies every file as ignored, needing formatting, or
# already formatted, performing the per-mode side effect (print diff / format
# in-place) inline. clang-format emits no output to stdout for files matched
# by .clang-format-ignore; an empty probe result means the file was skipped,
# not emptied, so it is recorded as ignored rather than diffed or written.
# ---------------------------------------------------------------------------
if [[ "$MODE" != "--list" ]]; then
  echo "Checking format for ${#FILES[@]} files under $TARGET_PATH..."
fi

NEED=()
IGNORED=()
TMP="$(mktemp)"
trap 'rm -f "$TMP"' EXIT
for f in "${FILES[@]}"; do
  "$CLANG_FORMAT" --style=file "$f" >"$TMP"
  if [[ ! -s "$TMP" ]]; then
    IGNORED+=("$f")
    continue
  fi
  if diff -q "$f" "$TMP" >/dev/null; then
    continue
  fi
  NEED+=("$f")
  case "$MODE" in
    --diff)
      echo "--- $f"
      diff -u "$f" "$TMP" || true
      ;;
    "")
      "$CLANG_FORMAT" -i --style=file "$f"
      ;;
  esac
done

# ---------------------------------------------------------------------------
# Per-mode summary
# ---------------------------------------------------------------------------
case "$MODE" in
  --list)
    echo "Files under $TARGET_PATH that would be reformatted (${#NEED[@]} of ${#FILES[@]}):"
    for f in ${NEED[@]+"${NEED[@]}"}; do
      echo "  $f"
    done
    echo "Files ignored via top-level .clang-format-ignore (${#IGNORED[@]} of ${#FILES[@]}):"
    for f in ${IGNORED[@]+"${IGNORED[@]}"}; do
      echo "  $f"
    done
    ;;

  --diff)
    if [[ ${#NEED[@]} -eq 0 ]]; then
      echo "All files already formatted."
    fi
    echo "Ignored ${#IGNORED[@]} of ${#FILES[@]} files via top-level .clang-format-ignore."
    ;;

  "")
    echo "Ignored ${#IGNORED[@]} of ${#FILES[@]} files via top-level .clang-format-ignore."
    echo "Done."
    ;;
esac
