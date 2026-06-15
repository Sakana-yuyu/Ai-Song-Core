#!/usr/bin/env bash
# Verify-detect.sh — exercise the detection logic end-to-end without real GPU
# hardware. Stubs `nvidia-smi` with a script that prints a fabricated GPU/driver
# line, then asserts the bootstrap detector picks the right channel.
#
# Run: bash scripts/verify-detect.sh
# Exits 0 if every case in the matrix passes; non-zero on first failure.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BOOTSTRAP="$ROOT/scripts/bootstrap.sh"

# Source just the detector + helpers from bootstrap.sh in a controlled subshell
# without running the full install. We do that by extracting the function
# definitions we need.
extract_funcs() {
    awk '
        /^ver_ge\(\)/ {emit=1}
        /^detect_torch_flavor\(\)/ {emit=1}
        /^note\(\)/ {emit=1}
        /^warn\(\)/ {emit=1}
        /^step\(\)/ {emit=1}
        emit { print }
        emit && /^}$/ {emit=0}
    ' "$BOOTSTRAP"
}

# Build a tmp script that:
#   - defines the helpers
#   - defines $uname_s (the detector branches on this)
#   - stubs nvidia-smi via a function that prints what we want
#   - calls detect_torch_flavor and prints the result
make_runner() {
    local name="$1" driver="$2" platform="${3:-Linux}"
    local tmpdir; tmpdir="$(mktemp -d)"
    local stub="$tmpdir/nvidia-smi"
    cat > "$stub" <<EOF
#!/usr/bin/env bash
# Mimic: nvidia-smi --query-gpu=name,driver_version --format=csv,noheader,nounits
echo "$name, $driver"
EOF
    chmod +x "$stub"

    local runner="$tmpdir/run.sh"
    cat > "$runner" <<EOF
#!/usr/bin/env bash
set -u
export PATH="$tmpdir:\$PATH"
uname_s="$platform"
$(extract_funcs)
detect_torch_flavor 2>/dev/null
EOF
    chmod +x "$runner"
    echo "$runner"
}

run_case() {
    local desc="$1" name="$2" driver="$3" platform="$4" expected="$5"
    local runner; runner="$(make_runner "$name" "$driver" "$platform")"
    local got; got="$(ASC_TORCH_FLAVOR='' bash "$runner" | tail -n1 | tr -d '\r')"
    if [[ "$got" == "$expected" ]]; then
        printf '  \033[32mPASS\033[0m %-55s -> %s\n' "$desc" "$got"
    else
        printf '  \033[31mFAIL\033[0m %-55s expected %s got %s\n' "$desc" "$expected" "$got"
        return 1
    fi
}

failures=0

echo '== consumer cards (modern drivers) =='
run_case "GTX 1080 + 535"   "NVIDIA GeForce GTX 1080 Ti"  "535.00" Linux cu121 || ((failures++))
run_case "RTX 2080 + 535"   "NVIDIA GeForce RTX 2080"     "535.00" Linux cu121 || ((failures++))
run_case "RTX 3090 + 545"   "NVIDIA GeForce RTX 3090 Ti"  "545.00" Linux cu121 || ((failures++))
run_case "RTX 4090 + 560"   "NVIDIA GeForce RTX 4090"     "560.94" Linux cu121 || ((failures++))
run_case "RTX 5070 + 575"   "NVIDIA GeForce RTX 5070"     "575.00" Linux cu128 || ((failures++))
run_case "RTX 5090 + 572"   "NVIDIA GeForce RTX 5090"     "572.10" Linux cu128 || ((failures++))

echo '== consumer cards (drivers too old) =='
run_case "RTX 4090 + 525"   "NVIDIA GeForce RTX 4090"     "525.10" Linux cpu   || ((failures++))
run_case "RTX 5090 + 555"   "NVIDIA GeForce RTX 5090"     "555.00" Linux cpu   || ((failures++))
run_case "RTX 3060 + 470"   "NVIDIA GeForce RTX 3060"     "470.00" Linux cpu   || ((failures++))

echo '== datacenter cards =='
run_case "A100 + 545"       "NVIDIA A100-SXM4-80GB"       "545.00" Linux cu121 || ((failures++))
run_case "H100 + 545"       "NVIDIA H100 80GB"            "545.00" Linux cu121 || ((failures++))
run_case "B200 + 575"       "NVIDIA B200"                 "575.00" Linux cu128 || ((failures++))

echo '== unknown cards (route by driver only) =='
run_case "Unknown + 580"    "NVIDIA Quadro RTX A6000"     "580.00" Linux cu128 || ((failures++))
run_case "Unknown + 540"    "NVIDIA Quadro RTX A6000"     "540.00" Linux cu121 || ((failures++))
run_case "Unknown + 470"    "NVIDIA Quadro RTX A6000"     "470.00" Linux cpu   || ((failures++))

echo '== platform fallbacks =='
run_case "macOS short circuit" "doesn't matter" "999"     Darwin cpu   || ((failures++))

echo '== ASC_TORCH_FLAVOR override =='
runner="$(mktemp)"
{
    extract_funcs
    echo 'uname_s="Linux"'
    echo 'detect_torch_flavor'
} > "$runner"
got="$(ASC_TORCH_FLAVOR=cu128 bash "$runner" | tail -n1 | tr -d '\r')"
if [[ "$got" == "cu128" ]]; then
    printf '  \033[32mPASS\033[0m %-55s -> %s\n' "ASC_TORCH_FLAVOR=cu128 honored" "$got"
else
    printf '  \033[31mFAIL\033[0m %-55s expected cu128 got %s\n' "ASC_TORCH_FLAVOR=cu128 honored" "$got"
    ((failures++))
fi
got="$(ASC_TORCH_FLAVOR=cpu bash "$runner" | tail -n1 | tr -d '\r')"
if [[ "$got" == "cpu" ]]; then
    printf '  \033[32mPASS\033[0m %-55s -> %s\n' "ASC_TORCH_FLAVOR=cpu honored" "$got"
else
    printf '  \033[31mFAIL\033[0m %-55s expected cpu got %s\n' "ASC_TORCH_FLAVOR=cpu honored" "$got"
    ((failures++))
fi

if (( failures > 0 )); then
    echo
    echo "FAILED: $failures case(s)"
    exit 1
fi
echo
echo 'OK'
