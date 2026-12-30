param(
    [string]$OutputRoot = "outputs/delivery/vod",
    [ValidateRange(0,1296)][int]$SmokeFrames = 0,
    [string]$PythonExecutable = "python"
)
$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $repoRoot
$names = @("PYTHONIOENCODING","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","FUSION_OUTPUT_ROOT","DOPPLER_CONTAMINATION")
$saved = @{}
foreach ($name in $names) { $saved[$name] = [Environment]::GetEnvironmentVariable($name,"Process") }
try {
    if (-not $env:VOD_DATA_ROOT) { throw "Set VOD_DATA_ROOT / 请设置外部 VoD 路径" }
    $target = [IO.Path]::GetFullPath($OutputRoot)
    if (Test-Path -LiteralPath $target) { throw "Existing output is protected / 已有输出受保护 $target" }
    $env:PYTHONIOENCODING = "utf-8"
    $env:OPENBLAS_NUM_THREADS = "1"
    $env:MKL_NUM_THREADS = "1"
    $modes = @("A_open","B_cl","C1_cl","C2_cl","T1_frozen","T2_semi","T3b_rad","T3b_full")
    foreach ($condition in @("clean","outlier01","outlier05")) {
        $env:FUSION_OUTPUT_ROOT = Join-Path $target $condition
        $env:DOPPLER_CONTAMINATION = @{clean="0";outlier01="0.01";outlier05="0.05"}[$condition]
        $extra = @()
        if ($SmokeFrames -gt 0) { $extra = @("--max-frames", "$SmokeFrames") }
        & $PythonExecutable -m src.infer smurf @modes @extra
        if ($LASTEXITCODE) { throw "Inference failed / 推理失败" }
        if ($SmokeFrames -eq 0) {
            & $PythonExecutable -m src.score smurf @modes
            if ($LASTEXITCODE) { throw "Scoring failed / 评分失败" }
        }
    }
    if ($SmokeFrames -gt 0) { Write-Output "Smoke only, no evaluation metrics / 仅冒烟测试，不生成评估指标" }
} finally {
    foreach ($name in $names) { [Environment]::SetEnvironmentVariable($name,$saved[$name],"Process") }
    Pop-Location
}
