<#
  Diagnostic only. Compare two builds of one backend using the same 60 s noise and
  reference. The production path can capture graphs. Trace mode exposes
  intermediate tensors, including every occurrence of a tiled decoder output.
  -Sm89RF enables IRO_CUDA_SM89_RF=1 for both CUDA builds and verifies the
  reference schedule on both paths. Auto decoding then expects TF32 by default.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Base,
    [Parameter(Mandatory)][string]$Exe,
    [Parameter(Mandatory)][string]$Voice,
    [Parameter(Mandatory)][string]$Noise,
    [Parameter(Mandatory)][string]$Out,
    [string]$Models=$env:IRODORI_MODELS,
    [ValidateSet('cuda','vulkan')][string]$Backend='cuda',
    [ValidateSet('auto','tf32','fp32','fp16_acc32')][string]$DecoderMath='auto',
    [ValidateSet('tf32','fp32','fp16_acc32')][string]$ExpectedAuto='fp16_acc32',
    [switch]$Sm89RF
)
$ErrorActionPreference='Stop'
$Backend=$Backend.ToLowerInvariant()
if ($Sm89RF -and $Backend -ne 'cuda') { throw '-Sm89RF requires CUDA' }
if ($Sm89RF -and -not $PSBoundParameters.ContainsKey('ExpectedAuto')) { $ExpectedAuto='tf32' }
$expected=if ($DecoderMath -eq 'auto') { $ExpectedAuto } else { $DecoderMath }
if ($expected -eq 'tf32' -and $Backend -ne 'cuda') { throw 'TF32 requires CUDA' }
$scope=if ($expected -eq 'tf32') { 'all' } else { 'off' }
if (!$Models) { $Models='models' }
if (Get-ChildItem Env:IRO_*) { throw 'Use a clean environment without IRO_* overrides' }
if (Test-Path -LiteralPath $Out) { throw 'Choose a fresh output directory' }
function Get-Digest([string]$Path) {
    (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}
function Confirm-Mode($run) {
    if ($run.status -ne 'ok' -or $run.backend -ne $Backend -or $run.dtype -ne 'bf16' -or
        $run.codec -ne 'fp32' -or $run.codec_math -ne $expected -or $run.decoder_tf32_scope -ne $scope -or
        $run.sample_rate -ne 48000 -or $run.last.samples -ne 2880000 -or $run.last.frames -ne 1500 -or
        $run.last.steps -ne 40 -or $run.last.seed -ne 42) { throw 'Unexpected long case metadata' }
    if ($Sm89RF -and ($run.last.reference_schedule -isnot [bool] -or !$run.last.reference_schedule)) {
        throw 'SM89 RF reference schedule was not active'
    }
}
$paths=[ordered]@{base=(Resolve-Path -LiteralPath $Base).Path;candidate=(Resolve-Path -LiteralPath $Exe).Path}
$files=[ordered]@{voice=$Voice;noise=$Noise;text="$PSScriptRoot/long.txt"}
$hashes=[ordered]@{}
foreach ($p in ($paths+$files).GetEnumerator()) { $hashes[$p.Key]=Get-Digest $p.Value }
$common=@('--backend',$Backend,'--models',$Models,'--dtype','bf16','--decoder-math',$DecoderMath.ToLowerInvariant(),
          '--seconds','60','--seed','42','--noise',$Noise,'--reference-audio',$Voice,
          '--text',(Get-Content $files.text -Encoding UTF8 -Raw).Trim(),'--budget-mib','6144')
$required=@('noise','latent','in_proj','modulations','text','speaker','reference_latent')
foreach ($i in 0..39) { $required+="velocity_$i"; $required+="step_$i" }
$required+='step_40'
foreach ($i in 0..11) {
    foreach ($name in 'block','block_all','attention_in','attention','attn_q','attn_k','attn_v','attn_y') {
        $required+="${name}_$i"
    }
}
foreach ($i in 0..24) { $required+="decoder_$i" }
New-Item -ItemType Directory -Path $Out | Out-Null
$hashes | ConvertTo-Json | Set-Content "$Out/inputs.json"
$records=@{}
foreach ($id in $paths.Keys) {
    $binary=$paths[$id]
    $dst="$Out/$id"
    New-Item -ItemType Directory -Path "$dst/trace" | Out-Null
    try {
        if ($Sm89RF) { $env:IRO_CUDA_SM89_RF='1' }
        & $binary benchmark @common --warmup 0 --runs 1 --verify-hashes > "$dst/production.jsonl" 2> "$dst/production.log"
        if ($LASTEXITCODE) { throw "$id production run failed" }
        $prod=Get-Content "$dst/production.jsonl" | ConvertFrom-Json | Where-Object last
        Confirm-Mode $prod
        $env:IRO_TRACE_HASHES='1'
        & $binary synthesize @common --steps 40 --no-trim --trace "$dst/trace" --output "$dst/trace.wav" > "$dst/stats.json" 2> "$dst/trace.log"
        if ($LASTEXITCODE) { throw "$id trace failed" }
    } finally {
        $env:IRO_TRACE_HASHES=$null
        if ($Sm89RF) { $env:IRO_CUDA_SM89_RF=$null }
    }
    Confirm-Mode (Get-Content "$dst/stats.json" -Raw | ConvertFrom-Json)
    $entries=@(Get-Content "$dst/trace.log" | Where-Object {$_ -match '^trace_sha256 '})
    $latest=@{}
    foreach ($entry in $entries) {
        if ($entry -notmatch '^trace_sha256 (\S+) (\d+) (\d+) ([a-fA-F0-9]{64})$') { throw "Malformed trace $entry" }
        $latest[$Matches[1]]=$Matches[4]
    }
    foreach ($key in $required) { if (!$latest.ContainsKey($key)) { throw "Missing $id tensor $key" } }
    if ($latest.noise -ne $hashes.noise) { throw "$id noise mismatch" }
    foreach ($key in $latest.Keys) {
        if ((Get-Digest "$dst/trace/$key.f32") -ne $latest[$key]) { throw "$id $key file mismatch" }
    }
    if ((Get-Digest "$dst/trace/audio.f32") -ne $prod.fp32_sha256 -or
        (Get-Digest "$dst/trace/audio.wav") -ne $prod.wav_sha256 -or
        (Get-Digest "$dst/trace.wav") -ne $prod.wav_sha256) { throw "$id trace and production differ" }
    $records[$id]=$entries+@($prod.fp32_sha256,$prod.wav_sha256)
    "$id verified $($entries.Count) traces, $($latest.Count) distinct tensors, FP32 and WAV"
}
foreach ($p in ($paths+$files).GetEnumerator()) {
    if ((Get-Digest $p.Value) -ne $hashes[$p.Key]) { throw "Input changed during the run $($p.Key)" }
}
if ($records.base.Count -ne $records.candidate.Count) { throw 'Trace lengths differ' }
for ($i=0;$i -lt $records.base.Count;$i++) {
    if ($records.base[$i] -cne $records.candidate[$i]) {
        throw "Mismatch at $i, $($records.base[$i]) vs $($records.candidate[$i])"
    }
}
$records.base | Set-Content "$Out/matches.txt"
'All ordered trace and production hashes match.'
