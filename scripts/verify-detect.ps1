#requires -Version 5.1
<#
.SYNOPSIS
  Verify the bootstrap.ps1 GPU detector against a hand-crafted matrix of
  GPU/driver combinations, without needing real NVIDIA hardware. We stub out
  `nvidia-smi` by overriding it as a function in scope.

.EXAMPLE
  pwsh.exe -File scripts/verify-detect.ps1
#>

$ErrorActionPreference = 'Stop'

$bootstrapPath = Join-Path $PSScriptRoot 'bootstrap.ps1'
$tokens = $null
$err    = $null
$ast    = [System.Management.Automation.Language.Parser]::ParseFile($bootstrapPath, [ref]$tokens, [ref]$err)
$wanted = @('Detect-TorchFlavor', 'Step', 'Note', 'Warn')
$funcDefs = $ast.FindAll({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and ($wanted -contains $n.Name) }, $true) |
    ForEach-Object { $_.Extent.Text }

if ($funcDefs.Count -lt $wanted.Count) {
    throw "Could not extract helper functions from bootstrap.ps1 (got $($funcDefs.Count) of $($wanted.Count))"
}
$funcs = $funcDefs

$failures = 0

function Run-Case {
    param(
        [string] $Desc,
        [string] $Name,
        [string] $Driver,
        [string] $Expected,
        [hashtable] $Env = @{}
    )

    $script:LASTEXITCODE = 0

    # Build a scriptblock that defines the funcs, stubs nvidia-smi, then calls the detector.
    $sb = [scriptblock]::Create(@"
        $($funcs -join "`n`n")

        # Stub nvidia-smi as a function so it shadows the binary in this scope.
        function nvidia-smi {
            Write-Output "$Name, $Driver"
            return
        }

        Detect-TorchFlavor
"@)

    foreach ($k in $Env.Keys) { Set-Item "Env:$k" $Env[$k] }

    try {
        $result = & $sb 2>$null | Select-Object -Last 1
        $result = "$result".Trim()
    } finally {
        foreach ($k in $Env.Keys) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
    }

    if ($result -eq $Expected) {
        Write-Host ("  PASS {0,-55} -> {1}" -f $Desc, $result) -ForegroundColor Green
    } else {
        Write-Host ("  FAIL {0,-55} expected {1} got {2}" -f $Desc, $Expected, $result) -ForegroundColor Red
        $script:failures++
    }
}

Write-Host '== consumer cards (modern drivers) =='
Run-Case "GTX 1080 + 535"  "NVIDIA GeForce GTX 1080 Ti" "535.00" "cu121"
Run-Case "RTX 2080 + 535"  "NVIDIA GeForce RTX 2080"    "535.00" "cu121"
Run-Case "RTX 3090 + 545"  "NVIDIA GeForce RTX 3090 Ti" "545.00" "cu121"
Run-Case "RTX 4090 + 560"  "NVIDIA GeForce RTX 4090"    "560.94" "cu121"
Run-Case "RTX 5070 + 575"  "NVIDIA GeForce RTX 5070"    "575.00" "cu128"
Run-Case "RTX 5090 + 572"  "NVIDIA GeForce RTX 5090"    "572.10" "cu128"

Write-Host '== consumer cards (drivers too old) =='
Run-Case "RTX 4090 + 525"  "NVIDIA GeForce RTX 4090"    "525.10" "cpu"
Run-Case "RTX 5090 + 555"  "NVIDIA GeForce RTX 5090"    "555.00" "cpu"
Run-Case "RTX 3060 + 470"  "NVIDIA GeForce RTX 3060"    "470.00" "cpu"

Write-Host '== datacenter cards =='
Run-Case "A100 + 545"      "NVIDIA A100-SXM4-80GB"      "545.00" "cu121"
Run-Case "H100 + 545"      "NVIDIA H100 80GB"           "545.00" "cu121"
Run-Case "B200 + 575"      "NVIDIA B200"                "575.00" "cu128"

Write-Host '== unknown cards (route by driver only) =='
Run-Case "Unknown + 580"   "NVIDIA Quadro RTX A6000"    "580.00" "cu128"
Run-Case "Unknown + 540"   "NVIDIA Quadro RTX A6000"    "540.00" "cu121"
Run-Case "Unknown + 470"   "NVIDIA Quadro RTX A6000"    "470.00" "cpu"

Write-Host '== ASC_TORCH_FLAVOR override =='
Run-Case "override cu128"  "NVIDIA GeForce RTX 4090"    "560.94" "cu128" @{ ASC_TORCH_FLAVOR = 'cu128' }
Run-Case "override cpu"    "NVIDIA GeForce RTX 4090"    "560.94" "cpu"   @{ ASC_TORCH_FLAVOR = 'cpu' }

if ($failures -gt 0) {
    Write-Host ""
    Write-Host "FAILED: $failures case(s)" -ForegroundColor Red
    exit 1
}
Write-Host ""
Write-Host 'OK' -ForegroundColor Green
