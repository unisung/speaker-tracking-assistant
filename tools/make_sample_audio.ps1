# 샘플 문장을 Windows 한국어 TTS로 합성합니다. (실제 사람의 녹음이 아닙니다)
# 사용: powershell -ExecutionPolicy Bypass -File tools\make_sample_audio.ps1 -OutDir <임시 폴더>
param([Parameter(Mandatory = $true)][string]$OutDir)

Add-Type -AssemblyName System.Speech
New-Item -ItemType Directory -Force $OutDir | Out-Null
$script = Import-Csv -Encoding UTF8 (Join-Path $PSScriptRoot '..\samples\demo_script.csv')
$format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(44100, 'Sixteen', 'Mono')
$pitch = @{ '1' = '-15%'; '2' = '+20%'; '3' = '+5%'; '4' = '-5%'; '0' = '+0%' }   # 화자별 음높이만 다르게 합성
foreach ($line in $script) {
    $synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
    $synth.SelectVoiceByHints('NotSet', 'NotSet', 0, [Globalization.CultureInfo]'ko-KR')
    $synth.SetOutputToWaveFile((Join-Path $OutDir ("line_{0}.wav" -f $line.line)), $format)
    $ssml = "<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' xml:lang='ko-KR'>" +
            "<prosody pitch='$($pitch[$line.speaker])'>$($line.text)</prosody></speak>"
    $synth.SpeakSsml($ssml)
    $synth.Dispose()
}
Write-Output "합성 완료: $($script.Count)개 문장"
