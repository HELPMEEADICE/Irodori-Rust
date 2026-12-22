# Formal timing only. A and B run in separate processes on the same device.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Base,
    [Parameter(Mandatory)][string]$Exe,
    [Parameter(Mandatory)][string]$Out,
    [ValidateSet('long','standard','15')][string[]]$Cases=@('long','standard','15'),
    [ValidateRange(5,100)][int]$Runs=8,
    [ValidateRange(2,50)][int]$Warmup=2,
    [string]$BaseRevision,
    [string]$Revision,
    [switch]$Reverse
)
$ErrorActionPreference='Stop'
if (Test-Path -LiteralPath $Out) {throw 'Use a new output directory'}
if (Get-ChildItem Env:IRO_*) {throw 'Run in a clean environment without IRO_* overrides'}
$bins=@{a=(Resolve-Path $Base).Path; b=(Resolve-Path $Exe).Path}
$hash=@{}
foreach($id in 'a','b') { $hash[$id]=(Get-FileHash -LiteralPath $bins[$id]).Hash }
New-Item -ItemType Directory $Out | Out-Null
$hash | ConvertTo-Json | Set-Content "$Out/hashes.json"
nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv > "$Out/device.csv"
if($LASTEXITCODE){throw 'nvidia-smi failed'}
$groups=if($Reverse){'b1','a1','a2','b2'}else{'a1','b1','b2','a2'}
$libraries=@{}
foreach($id in 'a','b') {
    $locations=@((Split-Path $bins[$id]))+@($env:Path -split ';' | Where-Object {$_})
    foreach ($library in 'cublas64_13.dll','cublasLt64_13.dll') {
        $found=$locations | ForEach-Object { Join-Path $_ $library } |
            Where-Object {Test-Path -LiteralPath $_ -PathType Leaf} | Select-Object -First 1
        if(!$found){throw "Missing $library"}
        $libraries["$id-$library"]=@{sha256=(Get-FileHash -LiteralPath $found).Hash
                                    version=(Get-Item -LiteralPath $found).VersionInfo.FileVersion}
    }
}
@{cases=$Cases; order=$groups; runs=$Runs; warmup=$Warmup; revisions=@{a=$BaseRevision;b=$Revision}
  binaries=$hash; libraries=$libraries; long=(Get-FileHash "$PSScriptRoot/long.txt").Hash
  steps=40; sample_rate=48000; dtype='bf16'; codec='fp32'; codec_math='tf32'
  decoder_tf32_scope='all'; IRO_CUDA_SM89_RF='1'} | ConvertTo-Json -Depth 5 | Set-Content "$Out/config.json"
try {
    $env:IRO_CUDA_SM89_RF='1'
    foreach($case in $Cases) {
        foreach ($group in $groups) {
            $id=$group.Substring(0,1)
            $binary=$bins[$id]
            if((Get-FileHash -LiteralPath $binary).Hash -ne $hash[$id]){throw 'Binary changed'}
            $dest="$Out/$case-$group"
            if($case -eq '15'){
                New-Item -ItemType Directory $dest | Out-Null
                & $binary benchmark --backend cuda --seconds 15 --decoder-math tf32 --budget-mib 6144 --warmup $Warmup --runs $Runs > "$dest/cuda-15.jsonl" 2> "$dest.log"
                if($LASTEXITCODE){throw '15 s benchmark failed'}
            } else {
                & "$PSScriptRoot/stress.ps1" -Exe $binary -Backend cuda -Case $case -Out $dest -DecoderMath tf32 -Warmup $Warmup -Runs $Runs -Telemetry *> "$dest.log"
            }
            $data=Get-Content "$dest/cuda-$case.jsonl" | ConvertFrom-Json | Where-Object last
            foreach($row in $data){
                if($row.last.diagnostic -or $row.backend -ne 'cuda' -or $row.dtype -ne 'bf16' -or
                   $row.sample_rate -ne 48000 -or $row.last.samples -ne 48000*$row.seconds -or
                   $row.last.steps -ne 40 -or $row.codec -ne 'fp32' -or $row.codec_math -ne 'tf32' -or
                   $row.decoder_tf32_scope -ne 'all' -or !$row.last.reference_schedule){
                    throw "Unexpected run metadata $dest"
                }
            }
            $times=if($case -eq 'standard'){'1,2,5,10,20,30,45,60'}elseif($case -eq 'long'){'60'}else{'15'}
            if((($data.seconds | Select-Object -Unique) -join ',') -ne $times){throw "Incorrect durations $dest"}
            foreach($series in ($data | Group-Object seconds)) {
                if(@($series.Group | Where-Object warmup).Count -ne $Warmup -or
                   @($series.Group | Where-Object { !$_.warmup }).Count -ne $Runs){throw "Run count mismatch $dest"}
            }
            if((Get-FileHash -LiteralPath $binary).Hash -ne $hash[$id]){throw 'Binary changed'}
            Write-Output "Verified $case $group"
        }
    }
} finally { $env:IRO_CUDA_SM89_RF=$null }
