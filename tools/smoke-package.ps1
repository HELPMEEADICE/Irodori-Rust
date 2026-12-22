<#
.SYNOPSIS
  Run real Windows release speech synthesis with only Windows on the child PATH.
.EXAMPLE
  .\tools\smoke-package.ps1 -Backend all -Models D:\models
.EXAMPLE
  .\tools\smoke-package.ps1 -Backend vulkan -Package 'D:\Portable TTS' -VulkanDevice 1
.NOTES
  Requires the GPU driver, original models and Windows PowerShell 5.1 or PowerShell 7.
  No SDK, Python or Rust tools are invoked. Both runs CUDA followed by Vulkan.
  All runs the dual package, then each single-backend package. The WAVs remain
  available for listening. Non-silence alone does not establish audio quality.
#>
[CmdletBinding()]
param(
    [ValidateSet('both','cuda','vulkan','all')][string]$Backend = 'both',
    [string]$Package,
    [string]$Models,
    [switch]$Sm89RF,
    [ValidateRange(0,65535)][int]$CudaDevice = 0,
    [ValidateRange(0,65535)][int]$VulkanDevice = 0,
    [string]$OutputDirectory = "$PSScriptRoot\..\artifacts\package-smoke",
    [ValidateRange(1,3600)][int]$TimeoutSeconds = 180,
    [ValidateSet('auto','fp32','tf32','fp16_acc32')][string]$DecoderMath,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$ReleaseId
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Invoke-ReleaseCommand([string]$Folder, [string]$Arguments) {
    $info = [Diagnostics.ProcessStartInfo]::new()
    $info.WorkingDirectory = $Folder
    $info.FileName = Join-Path $Folder 'irodori.exe'
    $info.Arguments = $Arguments
    $info.UseShellExecute = $false
    $info.RedirectStandardOutput = $true
    $info.RedirectStandardError = $true
    $info.StandardOutputEncoding = [Text.Encoding]::UTF8
    $info.StandardErrorEncoding = [Text.Encoding]::UTF8
    $vars = $info.EnvironmentVariables
    foreach ($name in @($vars.Keys)) {
        if ($name -match '^(CUDA_|CUBLAS_|NVRTC|VK_|VULKAN_|IRO_|IRODORI_|PYTHON|CONDA_)') {
            $vars.Remove($name)
        }
    }
    $vars['PATH'] = "$env:SystemRoot\System32;$env:SystemRoot"
    if ($Sm89RF) { $vars['IRO_CUDA_SM89_RF']='1' }
    if ($Models) { $vars['IRODORI_MODELS'] = $Models }
    $p = [Diagnostics.Process]::Start($info)
    try {
        $stdout = $p.StandardOutput.ReadToEndAsync()
        $stderr = $p.StandardError.ReadToEndAsync()
        if (!$p.WaitForExit(1000 * $TimeoutSeconds)) {
            $p.Kill()
            throw "Timed out in $Folder after $TimeoutSeconds s ($Arguments)"
        }
        $err = $stderr.GetAwaiter().GetResult()
        if ($p.ExitCode -ne 0) { throw "Exit $($p.ExitCode) in $Folder ($Arguments) $err" }
        Write-Verbose $err
        return ($stdout.GetAwaiter().GetResult() | ConvertFrom-Json)
    } finally { $p.Dispose() }
}

function Measure-ReleaseWave([string]$File) {
    # The program writes a canonical 44-byte PCM header, no extra chunks.
    $bytes = [IO.File]::ReadAllBytes($File)
    $count = 96000
    if ($bytes.Length -ne (44 + 2 * $count) -or
        [Text.Encoding]::ASCII.GetString($bytes,0,4) -cne 'RIFF' -or
        [BitConverter]::ToUInt32($bytes,4) -ne ($bytes.Length - 8) -or
        [Text.Encoding]::ASCII.GetString($bytes,8,8) -cne 'WAVEfmt ' -or
        [BitConverter]::ToUInt32($bytes,16) -ne 16 -or
        [BitConverter]::ToUInt16($bytes,20) -ne 1 -or
        [BitConverter]::ToUInt16($bytes,22) -ne 1 -or
        [BitConverter]::ToUInt32($bytes,24) -ne 48000 -or
        [BitConverter]::ToUInt32($bytes,28) -ne 96000 -or
        [BitConverter]::ToUInt16($bytes,32) -ne 2 -or
        [BitConverter]::ToUInt16($bytes,34) -ne 16 -or
        [Text.Encoding]::ASCII.GetString($bytes,36,4) -cne 'data' -or
        [BitConverter]::ToUInt32($bytes,40) -ne (2 * $count)) {
        throw "Expected two seconds of 48 kHz mono PCM16 WAV in $File"
    }
    $pcm = [int16[]]::new($count)
    [Buffer]::BlockCopy($bytes,44,$pcm,0,$count * 2)
    $sum = 0.0
    $squares = 0.0
    foreach ($s in $pcm) {
        $sum += $s
        $squares += [double]$s * $s
    }
    $ac = $squares / $count - [Math]::Pow($sum / $count,2)
    if ($ac -lt 16) { throw "Silent or near-constant audio in $File" }
    return [Math]::Round(10 * [Math]::Log10($ac / (32768.0 * 32768.0)),2)
}

if ($Sm89RF -and $Backend -ne 'cuda') {throw '-Sm89RF requires -Backend cuda'}
if (!$env:SystemRoot -or ![Environment]::Is64BitProcess) { throw 'Use 64-bit Windows PowerShell.' }
if ($Package -and $Backend -eq 'all') { throw 'Choose one package type when using -Package.' }
if ($Backend -eq 'vulkan' -and $DecoderMath -eq 'tf32') { throw 'Vulkan cannot use TF32.' }
if ($Package -and $ReleaseId) { throw 'Use either -Package or -ReleaseId.' }
if ($Models) { $Models = (Resolve-Path -LiteralPath $Models).Path }
$out = Join-Path $OutputDirectory ([Guid]::NewGuid().ToString('N'))
$out = (New-Item -ItemType Directory -Path $out).FullName
$packages = if ($Backend -eq 'all') { 'both','cuda','vulkan' } else { $Backend.ToLowerInvariant() }
# ASCII script source keeps the Japanese prompt intact in Windows PowerShell 5.1.
$text = -join [char[]](0x3053,0x3093,0x306b,0x3061,0x306f)
foreach ($build in $packages) {
    $dir = if ($Package) { $Package } elseif ($ReleaseId) {
        "$PSScriptRoot\..\dist\$ReleaseId\irodori-$build"
    } else { "$PSScriptRoot\..\dist\irodori-$build" }
    $dir = (Resolve-Path -LiteralPath $dir).Path
    $devices = Invoke-ReleaseCommand $dir 'devices'
    $expected = if ($build -eq 'both') { 'cuda','vulkan' } else { $build }
    $found = @($devices.PSObject.Properties.Name | Sort-Object)
    if (($found -join ',') -ne ($expected -join ',')) {
        throw "Unexpected devices backends in $dir ($found)"
    }
    foreach ($api in $expected) {
        $id = if ($api -eq 'cuda') { $CudaDevice } else { $VulkanDevice }
        $list = $devices.$api
        if ($list -isnot [array] -or $list.Length -le $id -or !$list[$id]) {
            throw "No $api device $id available in $dir"
        }
        $wav = Join-Path $out "$build-$api.wav"
        $cmd = "synthesize --backend $api --device $id --text $text --seed 42 --steps 40 --seconds 2 --no-trim --output `"$wav`""
        $math=if($api -ne 'cuda' -and $DecoderMath -eq 'tf32'){'fp32'}elseif($DecoderMath){$DecoderMath.ToLowerInvariant()}else{'auto'}
        if($DecoderMath){$cmd+=" --decoder-math $math"}
        $result = Invoke-ReleaseCommand $dir $cmd
        if ($math -eq 'auto') {
            $math=if($result.PSObject.Properties['decoder_fp16_ready'] -and $result.decoder_fp16_ready){'fp16_acc32'}
                  elseif($result.PSObject.Properties['decoder_tf32_supported'] -and $result.decoder_tf32_supported){'tf32'}else{'fp32'}
        }
        $actual=if($result.PSObject.Properties['codec_math']){$result.codec_math}else{'fp32'}
        if ($actual -ne $math -or $result.status -ne 'ok' -or $result.backend -ne $api -or $result.device -ne $id -or
            $result.last.steps -ne 40 -or $result.last.seed -ne 42 -or
            $result.last.samples -ne 96000 -or $result.sample_rate -ne 48000) {
            throw "Unexpected inference metadata for $build / $api"
        }
        if ($Sm89RF -and ($result.last.reference_schedule -isnot [bool] -or !$result.last.reference_schedule -or
            ($math -eq 'tf32' -and $result.decoder_tf32_scope -ne 'all'))) {
            throw 'Unexpected SM89 reference schedule or decoder scope'
        }
        $level = Measure-ReleaseWave $wav
        [pscustomobject]@{
            package = $build; backend = $api; device = $list[$id]; dtype = $result.dtype; codec_math = $actual
            ac_rms_dbfs = $level; sha256 = (Get-FileHash -LiteralPath $wav -Algorithm SHA256).Hash
            file = $wav
        }
    }
}
