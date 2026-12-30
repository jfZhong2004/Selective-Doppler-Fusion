$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force outputs/external | Out-Null
$repos = @(
    @("MCTrack", "https://github.com/megvii-research/MCTrack.git", "a648ee2763ea351a77ddb5232ca00d848d0e46c9"),
    @("4D_Radar_MOT", "https://github.com/dinggh0817/4D_Radar_MOT.git", "4eaca1b9cc043055a5de3b81dfddc0b22948ee23")
)
foreach ($repo in $repos) {
    $path = "outputs/external/$($repo[0])"
    if (-not (Test-Path $path)) {
        git clone $repo[1] $path
        if ($LASTEXITCODE) { throw "Clone failed / 克隆失败" }
        git -C $path checkout $repo[2]
        if ($LASTEXITCODE) { throw "Checkout failed / 版本切换失败" }
    }
    $head = git -C $path rev-parse HEAD
    if ($head -ne $repo[2]) { throw "Revision mismatch / 版本不一致 $path" }
    Write-Output "$($repo[0]) $head"
}
