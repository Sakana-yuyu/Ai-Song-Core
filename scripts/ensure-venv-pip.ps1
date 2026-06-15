param(
    [string]$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
)

$ErrorActionPreference = "Stop"

$rootPath = (Resolve-Path $Root).Path
$venvDir = Join-Path $rootPath ".venv"
$venvPython = Join-Path $venvDir "Scripts/python.exe"
$portablePython = Join-Path $rootPath ".python/python/python.exe"
$portableSite = Join-Path $rootPath ".python/python/Lib/site-packages"
$venvSite = Join-Path $venvDir "Lib/site-packages"
$cacheDir = Join-Path $rootPath ".cache/downloads"
$pipIniSrc = Join-Path $rootPath "backend/pip.ini"
$pipIniDst = Join-Path $venvDir "pip.ini"

function Test-Pip {
    if (-not (Test-Path $venvPython)) {
        return $false
    }
    & cmd /c "`"$venvPython`" -m pip --version >nul 2>nul"
    return $LASTEXITCODE -eq 0
}

function Invoke-VenvPython {
    param(
        [string]$Arguments
    )
    & cmd /c "`"$venvPython`" $Arguments"
    return $LASTEXITCODE
}

function Copy-PipConfig {
    if (Test-Path $pipIniSrc) {
        New-Item -ItemType Directory -Force -Path $venvDir | Out-Null
        Copy-Item -LiteralPath $pipIniSrc -Destination $pipIniDst -Force
    }
}

# Offline pip repair: copy the pip / setuptools / pkg_resources packages that
# already ship inside the portable CPython's site-packages into the freshly
# created venv. This is the most reliable bootstrap for python-build-standalone
# runtimes (whose `ensurepip` is frequently broken) and requires NO network,
# because the portable interpreter is always bundled with the app.
function Copy-PipFromBase {
    if (-not (Test-Path $portableSite)) {
        Write-Host "[pip] portable site-packages not found: $portableSite"
        return $false
    }
    New-Item -ItemType Directory -Force -Path $venvSite | Out-Null
    # Package directories + their dist-info metadata that make `python -m pip`
    # and `pip install` work end to end (pkg_resources/setuptools included so
    # that wheel builds do not fail with the pkg_resources path corruption bug).
    $patterns = @(
        "pip", "pip-*.dist-info",
        "setuptools", "setuptools-*.dist-info",
        "pkg_resources", "_distutils_hack", "distutils-precedence.pth",
        "wheel", "wheel-*.dist-info"
    )
    $copied = $false
    foreach ($pat in $patterns) {
        Get-ChildItem -LiteralPath $portableSite -Filter $pat -ErrorAction SilentlyContinue | ForEach-Object {
            $dest = Join-Path $venvSite $_.Name
            Copy-Item -LiteralPath $_.FullName -Destination $dest -Recurse -Force
            $copied = $true
        }
    }
    return $copied
}

if (-not (Test-Path $venvPython)) {
    if (-not (Test-Path $portablePython)) {
        throw "venv python and portable Python are both missing: $portablePython"
    }
    Write-Host "[pip] .venv missing, creating it with portable Python..."
    & $portablePython -m venv $venvDir
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $venvPython)) {
        throw "failed to create .venv"
    }
}

Copy-PipConfig

if (Test-Pip) {
    Write-Host "[pip] pip is available"
    exit 0
}

Write-Host "[pip] pip is missing, copying pip from bundled portable Python (offline)..."
if (Copy-PipFromBase) {
    if (Test-Pip) {
        Copy-PipConfig
        Write-Host "[pip] pip restored from portable Python (offline)"
        exit 0
    }
}

Write-Host "[pip] offline copy did not yield a working pip, trying ensurepip..."
[void](Invoke-VenvPython "-m ensurepip --default-pip --upgrade")
if (Test-Pip) {
    Copy-PipConfig
    Write-Host "[pip] ensurepip repaired pip"
    exit 0
}

Write-Host "[pip] ensurepip failed, trying get-pip.py..."
New-Item -ItemType Directory -Force -Path $cacheDir | Out-Null
$getPip = Join-Path $cacheDir "get-pip.py"
$urls = @(
    "https://mirrors.aliyun.com/pypi/get-pip.py",
    "https://bootstrap.pypa.io/get-pip.py"
)

if (Test-Path $getPip) {
    $content = Get-Content -LiteralPath $getPip -TotalCount 20 -ErrorAction SilentlyContinue
    if (-not ($content -match "import|def |if __name__")) {
        Remove-Item -LiteralPath $getPip -Force
    }
}

foreach ($url in $urls) {
    if (Test-Path $getPip) {
        break
    }
    try {
        Write-Host "[pip] downloading $url"
        Invoke-WebRequest -Uri $url -OutFile $getPip -UseBasicParsing -TimeoutSec 60
    } catch {
        Write-Host "[pip] download failed: $($_.Exception.Message)"
    }
}

if (-not (Test-Path $getPip)) {
    throw "failed to download get-pip.py"
}

[void](Invoke-VenvPython "`"$getPip`" -i https://mirrors.aliyun.com/pypi/simple")
if (-not (Test-Pip)) {
    throw "failed to repair pip with ensurepip and get-pip.py"
}

Copy-PipConfig
Write-Host "[pip] get-pip.py repaired pip"
exit 0
