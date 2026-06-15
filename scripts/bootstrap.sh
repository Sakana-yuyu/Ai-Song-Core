#!/usr/bin/env bash
# bootstrap.sh — Linux / macOS
# Sets up a portable, reproducible runtime for Ai-Song-Creater.
#
# Mirrors scripts/bootstrap.ps1: downloads python-build-standalone into .python/,
# creates .venv/, detects GPU, installs the matching torch flavor + the locked
# dependencies, then frontend deps.
#
# Torch flavor selection:
#   - GPU OK      -> requirements-torch.txt (cu121 wheels)
#   - otherwise   -> requirements-torch-cpu.txt (~1.5 GB smaller, always works)
# A GPU is "OK" only if nvidia-smi is in PATH AND reports a non-empty GPU AND
# the driver version is >= 530.30 (Linux) / 531.14 (Windows). On macOS this
# always returns cpu.
# Override: ASC_TORCH_FLAVOR=cu121|cpu before invoking.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY_DIR="$ROOT/.python"
VENV_DIR="$ROOT/.venv"
BACKEND_DIR="$ROOT/backend"
FRONTEND_DIR="$ROOT/frontend"

PY_VERSION="3.11.9"
PBS_RELEASE="20240814"

uname_s="$(uname -s)"
uname_m="$(uname -m)"
case "$uname_s-$uname_m" in
    Linux-x86_64)   PBS_ARCH="x86_64-unknown-linux-gnu-install_only" ;;
    Linux-aarch64)  PBS_ARCH="aarch64-unknown-linux-gnu-install_only" ;;
    Darwin-x86_64)  PBS_ARCH="x86_64-apple-darwin-install_only" ;;
    Darwin-arm64)   PBS_ARCH="aarch64-apple-darwin-install_only" ;;
    *) echo "Unsupported platform: $uname_s-$uname_m" >&2; exit 1 ;;
esac

PBS_URL="https://github.com/indygreg/python-build-standalone/releases/download/${PBS_RELEASE}/cpython-${PY_VERSION}+${PBS_RELEASE}-${PBS_ARCH}.tar.gz"
PBS_TARBALL="${TMPDIR:-/tmp}/cpython-${PY_VERSION}-${PBS_RELEASE}.tar.gz"
PYTHON_EXE="$PY_DIR/python/bin/python3"
VENV_PY="$VENV_DIR/bin/python"

step() { printf '\033[1;36m==> %s\033[0m\n' "$*"; }
note() { printf '    %s\n' "$*"; }
warn() { printf '\033[1;33m    %s\033[0m\n' "$*"; }

# Compare two dotted version strings: returns 0 if $1 >= $2, 1 otherwise.
ver_ge() {
    local IFS=.
    local i a=( $1 ) b=( $2 )
    for ((i = ${#a[@]}; i < ${#b[@]}; i++)); do a[i]=0; done
    for ((i = 0; i < ${#a[@]}; i++)); do
        if [[ -z "${b[i]:-}" ]]; then b[i]=0; fi
        if ((10#${a[i]} > 10#${b[i]})); then return 0; fi
        if ((10#${a[i]} < 10#${b[i]})); then return 1; fi
    done
    return 0
}

detect_torch_flavor() {
    if [[ "${ASC_TORCH_FLAVOR:-}" =~ ^(cu121|cu128|cpu)$ ]]; then
        note "ASC_TORCH_FLAVOR=$ASC_TORCH_FLAVOR (override)"
        echo "$ASC_TORCH_FLAVOR"
        return
    fi

    # macOS: no CUDA, always CPU.
    if [[ "$uname_s" == "Darwin" ]]; then
        note "macOS detected -> cpu"
        echo "cpu"; return
    fi

    if ! command -v nvidia-smi >/dev/null 2>&1; then
        note "nvidia-smi not found -> cpu"
        echo "cpu"; return
    fi

    local out
    if ! out=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader,nounits 2>/dev/null); then
        note "nvidia-smi failed -> cpu"
        echo "cpu"; return
    fi
    if [[ -z "$out" ]]; then
        note "nvidia-smi returned no GPU -> cpu"
        echo "cpu"; return
    fi

    local first name driver
    first="$(echo "$out" | head -n1)"
    name="$(echo "$first" | awk -F',' '{gsub(/^ +| +$/, "", $1); print $1}')"
    driver="$(echo "$first" | awk -F',' '{gsub(/^ +| +$/, "", $2); print $2}')"
    if [[ -z "$name" || -z "$driver" ]]; then
        note "nvidia-smi gave unexpected output: '$first' -> cpu"
        echo "cpu"; return
    fi

    # Identify generation. Bash regex doesn't support \b — fake it with [^A-Z0-9].
    local upper="${name^^}"
    local pad=" $upper "
    local gen="unknown"
    if [[ "$pad" =~ [^0-9A-Z]50[0-9]{2}[^0-9A-Z] || "$pad" =~ [^0-9A-Z]B100[^0-9A-Z] || "$pad" =~ [^0-9A-Z]B200[^0-9A-Z] ]]; then
        gen="blackwell"
    elif [[ "$pad" =~ [^0-9A-Z]40[0-9]{2}[^0-9A-Z] ]]; then gen="ada"
    elif [[ "$pad" =~ [^0-9A-Z]30[0-9]{2}[^0-9A-Z] ]]; then gen="ampere"
    elif [[ "$pad" =~ [^0-9A-Z]20[0-9]{2}[^0-9A-Z] ]]; then gen="turing"
    elif [[ "$pad" =~ [^0-9A-Z]10[0-9]{2}[^0-9A-Z] ]]; then gen="pascal"
    elif [[ "$pad" =~ [^0-9A-Z](A100|A800|A30|A40)[^0-9A-Z] ]]; then gen="dc-ampere"
    elif [[ "$pad" =~ [^0-9A-Z](H100|H200|H800)[^0-9A-Z] ]]; then gen="dc-hopper"
    fi

    # CUDA driver minimums (Linux: 530.30 for cu121, 570.0 for cu128).
    local min_cu121="530.30"
    local min_cu128="570.0"

    case "$gen" in
        blackwell)
            if ver_ge "$driver" "$min_cu128"; then
                note "GPU: $name [Blackwell] driver $driver >= $min_cu128 -> cu128"
                echo "cu128"; return
            fi
            warn "GPU: $name [Blackwell] driver $driver < $min_cu128 (CUDA 12.8 minimum); cu121 wheels lack sm_120 kernels -> cpu"
            echo "cpu"; return
            ;;
        ada|ampere|turing|pascal|dc-ampere|dc-hopper)
            if ver_ge "$driver" "$min_cu121"; then
                note "GPU: $name [$gen] driver $driver >= $min_cu121 -> cu121"
                echo "cu121"; return
            fi
            warn "GPU: $name [$gen] driver $driver < $min_cu121 (CUDA 12.1 minimum) -> cpu"
            echo "cpu"; return
            ;;
        *)
            if ver_ge "$driver" "$min_cu128"; then
                note "Unknown GPU: $name driver $driver >= $min_cu128 -> cu128 (newest channel)"
                echo "cu128"; return
            fi
            if ver_ge "$driver" "$min_cu121"; then
                note "Unknown GPU: $name driver $driver >= $min_cu121 -> cu121"
                echo "cu121"; return
            fi
            warn "Unknown GPU: $name driver $driver below CUDA 12.1 minimum ($min_cu121) -> cpu"
            echo "cpu"; return
            ;;
    esac
}

persist_flavor() {
    local flavor="$1"
    local state_dir state_file
    case "$uname_s" in
        Darwin) state_dir="$HOME/Library/Application Support/AiSongCreater" ;;
        *)      state_dir="${XDG_DATA_HOME:-$HOME/.local/share}/AiSongCreater" ;;
    esac
    state_file="$state_dir/state.json"
    mkdir -p "$state_dir"

    if command -v python3 >/dev/null 2>&1; then
        python3 - "$state_file" "$flavor" <<'PY'
import json, os, sys
p, flavor = sys.argv[1], sys.argv[2]
state = {}
if os.path.isfile(p):
    try:
        with open(p, encoding="utf-8") as f: state = json.load(f)
    except Exception:
        state = {}
state["torch_flavor"] = flavor
with open(p, "w", encoding="utf-8") as f:
    json.dump(state, f, indent=2)
PY
    else
        # Fallback: minimal JSON, may overwrite other keys if they exist.
        printf '{"torch_flavor":"%s"}\n' "$flavor" > "$state_file"
    fi
    note "Recorded torch_flavor=$flavor in $state_file"
}

# --- 1. Portable CPython ----------------------------------------------------
if [ ! -x "$PYTHON_EXE" ]; then
    step "Downloading portable Python $PY_VERSION"
    if [ ! -f "$PBS_TARBALL" ]; then
        if command -v curl >/dev/null 2>&1; then
            curl -fL --retry 3 -o "$PBS_TARBALL" "$PBS_URL"
        else
            wget -O "$PBS_TARBALL" "$PBS_URL"
        fi
    fi
    step "Extracting to $PY_DIR"
    rm -rf "$PY_DIR"
    mkdir -p "$PY_DIR"
    tar -xzf "$PBS_TARBALL" -C "$PY_DIR"
    [ -x "$PYTHON_EXE" ] || { echo "Extraction failed: $PYTHON_EXE missing" >&2; exit 1; }
else
    step "Portable Python already present at $PYTHON_EXE"
fi

# --- 2. .venv ---------------------------------------------------------------
if [ ! -x "$VENV_PY" ]; then
    step "Creating .venv from portable Python"
    "$PYTHON_EXE" -m venv "$VENV_DIR"
fi
step "Upgrading pip / setuptools / wheel"
"$VENV_PY" -m pip install --upgrade pip setuptools wheel

# --- 3. PyTorch -------------------------------------------------------------
step "Detecting GPU"
FLAVOR="$(detect_torch_flavor)"
case "$FLAVOR" in
    cu128) REQ="$BACKEND_DIR/requirements-torch-cu128.txt" ;;
    cu121) REQ="$BACKEND_DIR/requirements-torch.txt" ;;
    *)     REQ="$BACKEND_DIR/requirements-torch-cpu.txt" ;;
esac
step "Installing torch / torchaudio / torchvision ($FLAVOR)"
if ! "$VENV_PY" -m pip install -r "$REQ"; then
    case "$FLAVOR" in
        cu128)
            warn "cu128 install failed; retrying with cu121"
            if "$VENV_PY" -m pip install -r "$BACKEND_DIR/requirements-torch.txt"; then
                FLAVOR="cu121"
            else
                warn "cu121 also failed; falling back to cpu"
                "$VENV_PY" -m pip install -r "$BACKEND_DIR/requirements-torch-cpu.txt"
                FLAVOR="cpu"
            fi
            ;;
        cu121)
            warn "cu121 install failed; retrying with cpu"
            "$VENV_PY" -m pip install -r "$BACKEND_DIR/requirements-torch-cpu.txt"
            FLAVOR="cpu"
            ;;
        *)
            echo "torch (cpu) install failed" >&2
            exit 1
            ;;
    esac
fi
persist_flavor "$FLAVOR"

# --- 4. Locked deps ---------------------------------------------------------
step "Installing locked dependencies"
"$VENV_PY" -m pip install -r "$BACKEND_DIR/requirements.lock"

# --- 5. Frontend ------------------------------------------------------------
if [ -f "$FRONTEND_DIR/package.json" ]; then
    if command -v npm >/dev/null 2>&1; then
        step "Installing frontend npm dependencies"
        (cd "$FRONTEND_DIR" && npm install)
    else
        echo "npm not found in PATH — skipping frontend install."
    fi
fi

step "Bootstrap complete (torch flavor: $FLAVOR). Run scripts/start.sh to launch."
