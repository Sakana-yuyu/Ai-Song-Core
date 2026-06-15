# bootstrap.ps1 — Windows / PowerShell
# Sets up a portable, reproducible runtime for Ai-Song-Creater.
#
# What it does:
#   1. Downloads a python-build-standalone CPython 3.11 into .python\
#      (no system Python required; the project becomes self-contained).
#   2. Creates .venv\ from that interpreter.
#   3. Detects whether an NVIDIA GPU + driver >= 531.14 is present, then
#      installs the matching PyTorch flavor:
#        - GPU OK    -> requirements-torch.txt (cu121 wheels)
#        - otherwise -> requirements-torch-cpu.txt (cpu wheels, ~1.5 GB smaller)
#      The chosen flavor is recorded in %LOCALAPPDATA%\AiSongCreater\state.json
#      so the Tauri launcher reuses the same decision.
#   4. Installs the rest of backend\requirements.lock.
#   5. Installs frontend npm dependencies.
#
# Re-running is idempotent: if .python\ and .venv\ already exist, this script
# only refreshes Python deps and node_modules.
#
# Force a flavor by setting $env:ASC_TORCH_FLAVOR = 'cu121' | 'cpu' before
# invoking this script.

$ErrorActionPreference = 'Stop'

$Root        = Split-Path -Parent $PSScriptRoot
$PyDir       = Join-Path $Root '.python'
$VenvDir     = Join-Path $Root '.venv'
$VenvPy      = Join-Path $VenvDir 'Scripts\python.exe'
$BackendDir  = Join-Path $Root 'backend'
$FrontendDir = Join-Path $Root 'frontend'

$PyVersion   = '3.11.9'
$PbsRelease  = '20240814'
$PbsArch     = 'x86_64-pc-windows-msvc-shared-install_only'
$PbsUrl      = "https://github.com/indygreg/python-build-standalone/releases/download/$PbsRelease/cpython-$PyVersion+$PbsRelease-$PbsArch.tar.gz"
$PbsTarball  = Join-Path $env:TEMP "cpython-$PyVersion-$PbsRelease.tar.gz"

function Step($msg) { Write-Host "==> $msg" -ForegroundColor Cyan }
function Note($msg) { Write-Host "    $msg" -ForegroundColor DarkGray }
function Warn($msg) { Write-Host "    $msg" -ForegroundColor Yellow }

# Pick a PyTorch wheel channel based on the GPU.
#
# Channel matrix:
#   RTX 50xx (Blackwell)            -> cu128 (driver >= 570) else cpu
#   RTX 40xx / 30xx / 20xx / GTX 10 -> cu121 (driver >= 531.14) else cpu
#   Datacenter (A100/H100)          -> cu121
#   Datacenter (B100/B200)          -> cu128
#   No nvidia-smi / unknown         -> cpu
#
# Override: set $env:ASC_TORCH_FLAVOR = 'cu121' | 'cu128' | 'cpu'.
function Detect-TorchFlavor {
    if ($env:ASC_TORCH_FLAVOR -in @('cu121', 'cu128', 'cpu')) {
        Note "ASC_TORCH_FLAVOR=$($env:ASC_TORCH_FLAVOR) (override)"
        return $env:ASC_TORCH_FLAVOR
    }

    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if (-not $smi) {
        Note 'nvidia-smi not found in PATH -> cpu'
        return 'cpu'
    }

    try {
        $out = & nvidia-smi --query-gpu=name,driver_version --format=csv,noheader,nounits 2>$null
    } catch {
        Note "nvidia-smi failed: $_  -> cpu"
        return 'cpu'
    }
    if ($LASTEXITCODE -ne 0 -or -not $out) {
        Note 'nvidia-smi returned no GPU -> cpu'
        return 'cpu'
    }

    $first = ($out -split "`n" | Select-Object -First 1).Trim()
    $parts = $first -split ',\s*'
    if ($parts.Count -lt 2 -or [string]::IsNullOrWhiteSpace($parts[0])) {
        Note "nvidia-smi gave unexpected output: '$first' -> cpu"
        return 'cpu'
    }

    $name      = $parts[0].Trim()
    $driverStr = $parts[1].Trim()
    $driverVer = 0.0
    if (-not [double]::TryParse($driverStr, [ref]$driverVer)) {
        Note "could not parse driver version '$driverStr' -> cpu"
        return 'cpu'
    }

    # Identify generation by 4-digit consumer model token (10/20/30/40/50)
    # and a few datacenter SKUs.
    $upper = $name.ToUpperInvariant()
    $gen = 'unknown'
    if ($upper -match '\b50\d{2}\b' -or $upper -match '\bB100\b' -or $upper -match '\bB200\b') { $gen = 'blackwell' }
    elseif ($upper -match '\b40\d{2}\b') { $gen = 'ada' }
    elseif ($upper -match '\b30\d{2}\b') { $gen = 'ampere' }
    elseif ($upper -match '\b20\d{2}\b') { $gen = 'turing' }
    elseif ($upper -match '\b10\d{2}\b') { $gen = 'pascal' }
    elseif ($upper -match '\bA100\b' -or $upper -match '\bA800\b' -or $upper -match '\bA30\b' -or $upper -match '\bA40\b') { $gen = 'dc-ampere' }
    elseif ($upper -match '\bH100\b' -or $upper -match '\bH200\b' -or $upper -match '\bH800\b') { $gen = 'dc-hopper' }

    $minCu121 = 531.14
    $minCu128 = 570.0

    switch ($gen) {
        'blackwell' {
            if ($driverVer -ge $minCu128) {
                Note "GPU '$name' [Blackwell] driver $driverVer >= $minCu128 -> cu128"
                return 'cu128'
            }
            Warn "GPU '$name' [Blackwell] driver $driverVer < $minCu128 (CUDA 12.8 minimum). cu121 wheels lack sm_120 kernels -> cpu (please update driver)"
            return 'cpu'
        }
        { $_ -in @('ada', 'ampere', 'turing', 'pascal', 'dc-ampere', 'dc-hopper') } {
            if ($driverVer -ge $minCu121) {
                Note "GPU '$name' [$gen] driver $driverVer >= $minCu121 -> cu121"
                return 'cu121'
            }
            Warn "GPU '$name' [$gen] driver $driverVer < $minCu121 (CUDA 12.1 minimum) -> cpu"
            return 'cpu'
        }
        default {
            # Unknown card: route by driver only.
            if ($driverVer -ge $minCu128) {
                Note "Unknown GPU '$name' driver $driverVer >= $minCu128 -> cu128 (newest channel)"
                return 'cu128'
            }
            if ($driverVer -ge $minCu121) {
                Note "Unknown GPU '$name' driver $driverVer >= $minCu121 -> cu121"
                return 'cu121'
            }
            Warn "Unknown GPU '$name' driver $driverVer below CUDA 12.1 minimum ($minCu121) -> cpu"
            return 'cpu'
        }
    }
}

# --- 1. Portable CPython ----------------------------------------------------
$pythonExe = Join-Path $PyDir 'python\python.exe'
if (-not (Test-Path $pythonExe)) {
    Step "Downloading portable Python $PyVersion"
    if (-not (Test-Path $PbsTarball)) {
        Invoke-WebRequest -Uri $PbsUrl -OutFile $PbsTarball -UseBasicParsing
    }
    Step "Extracting to $PyDir"
    if (Test-Path $PyDir) { Remove-Item $PyDir -Recurse -Force }
    New-Item -ItemType Directory -Path $PyDir | Out-Null
    tar -xzf $PbsTarball -C $PyDir
    if (-not (Test-Path $pythonExe)) {
        throw "Portable Python extraction failed: $pythonExe not found"
    }
} else {
    Step "Portable Python already present at $pythonExe"
}

# --- 2. .venv ---------------------------------------------------------------
if (-not (Test-Path $VenvPy)) {
    Step "Creating .venv from portable Python"
    & $pythonExe -m venv $VenvDir
}
Step "Upgrading pip / setuptools / wheel"
& $VenvPy -m pip install --upgrade pip setuptools wheel

# --- 3. PyTorch (separate index) -------------------------------------------
Step "Detecting GPU"
$flavor = Detect-TorchFlavor
$reqFile = switch ($flavor) {
    'cu128' { 'requirements-torch-cu128.txt' }
    'cu121' { 'requirements-torch.txt' }
    default { 'requirements-torch-cpu.txt' }
}
Step "Installing torch / torchaudio / torchvision ($flavor)"
& $VenvPy -m pip install -r (Join-Path $BackendDir $reqFile)
if ($LASTEXITCODE -ne 0) {
    if ($flavor -eq 'cu128') {
        Warn 'cu128 install failed; retrying with cu121'
        & $VenvPy -m pip install -r (Join-Path $BackendDir 'requirements-torch.txt')
        if ($LASTEXITCODE -ne 0) {
            Warn 'cu121 also failed; falling back to cpu wheels'
            & $VenvPy -m pip install -r (Join-Path $BackendDir 'requirements-torch-cpu.txt')
            if ($LASTEXITCODE -ne 0) { throw 'torch install failed for cu128, cu121, and cpu' }
            $flavor = 'cpu'
        } else {
            $flavor = 'cu121'
        }
    } elseif ($flavor -eq 'cu121') {
        Warn 'cu121 install failed; retrying with cpu wheels as fallback'
        & $VenvPy -m pip install -r (Join-Path $BackendDir 'requirements-torch-cpu.txt')
        if ($LASTEXITCODE -ne 0) { throw 'torch install failed for both cu121 and cpu' }
        $flavor = 'cpu'
    } else {
        throw 'torch (cpu) install failed'
    }
}

# Persist chosen flavor so the Tauri launcher's bootstrap.rs picks the same
# branch when it runs verify / future re-installs.
$stateFile = Join-Path $env:LOCALAPPDATA 'AiSongCreater\state.json'
if (Test-Path $stateFile) {
    try {
        $state = Get-Content $stateFile -Raw | ConvertFrom-Json
    } catch { $state = [PSCustomObject]@{} }
} else {
    $stateDir = Split-Path $stateFile -Parent
    New-Item -ItemType Directory -Path $stateDir -Force | Out-Null
    $state = [PSCustomObject]@{}
}
$state | Add-Member -Force -NotePropertyName torch_flavor -NotePropertyValue $flavor
$state | ConvertTo-Json -Depth 6 | Set-Content -Path $stateFile -Encoding UTF8
Note "Recorded torch_flavor=$flavor in $stateFile"

# --- 4. The rest of the lock ------------------------------------------------
Step "Installing locked dependencies (this can take a while)"
& $VenvPy -m pip install -r (Join-Path $BackendDir 'requirements.lock')

# --- 5. Frontend ------------------------------------------------------------
if (Test-Path (Join-Path $FrontendDir 'package.json')) {
    Step "Installing frontend npm dependencies"
    Push-Location $FrontendDir
    try {
        if (Get-Command npm -ErrorAction SilentlyContinue) {
            npm install
        } else {
            Write-Warning "npm not found in PATH — skipping frontend install."
        }
    } finally { Pop-Location }
}

Step "Bootstrap complete. Run scripts\start.ps1 to launch."
