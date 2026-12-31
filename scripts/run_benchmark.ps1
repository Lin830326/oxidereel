[CmdletBinding()]
param(
    [switch]$SkipBuild
)

$ErrorActionPreference = 'Continue'

$RepoRoot = Split-Path -Parent $PSScriptRoot
$TargetDir = Join-Path $RepoRoot 'target'
$BenchTmp = Join-Path $TargetDir 'bench_tmp'
$ReportPath = Join-Path $TargetDir 'benchmark_report.json'
$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)

function Write-Utf8NoBom {
    param(
        [string]$Path,
        [string]$Content
    )
    $parent = Split-Path -Parent $Path
    if ($parent -and -not (Test-Path $parent)) {
        New-Item -ItemType Directory -Force -Path $parent | Out-Null
    }
    [System.IO.File]::WriteAllText($Path, $Content, $Utf8NoBom)
}

function Format-ArgList {
    param([string[]]$ArgArray)
    $escaped = foreach ($a in $ArgArray) {
        if ($a -match '[\s"]') {
            '"' + ($a -replace '"', '\"') + '"'
        } else {
            $a
        }
    }
    return ($escaped -join ' ')
}

function Invoke-RedirectedProcess {
    param(
        [string]$FilePath,
        [string[]]$Arguments,
        [string]$WorkingDirectory,
        [string]$TempPrefix
    )
    $outFile = Join-Path $BenchTmp "${TempPrefix}_stdout.txt"
    $errFile = Join-Path $BenchTmp "${TempPrefix}_stderr.txt"
    $argStr = Format-ArgList -ArgArray $Arguments

    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    if ([string]::IsNullOrEmpty($argStr)) {
        $proc = Start-Process -FilePath $FilePath -WorkingDirectory $WorkingDirectory -NoNewWindow -Wait -PassThru -RedirectStandardOutput $outFile -RedirectStandardError $errFile
    } else {
        $proc = Start-Process -FilePath $FilePath -ArgumentList $argStr -WorkingDirectory $WorkingDirectory -NoNewWindow -Wait -PassThru -RedirectStandardOutput $outFile -RedirectStandardError $errFile
    }
    $sw.Stop()

    $stdout = if (Test-Path $outFile) { [System.IO.File]::ReadAllText($outFile, [System.Text.Encoding]::UTF8) } else { '' }
    $stderr = if (Test-Path $errFile) { [System.IO.File]::ReadAllText($errFile, [System.Text.Encoding]::UTF8) } else { '' }

    return [ordered]@{
        exit_code  = [int]$proc.ExitCode
        elapsed_ms = [math]::Round($sw.Elapsed.TotalMilliseconds, 2)
        stdout     = $stdout.TrimEnd()
        stderr     = $stderr.TrimEnd()
    }
}

function Get-FfprobeStreamInfo {
    param(
        [string]$MediaPath,
        [string]$TempPrefix
    )
    $res = Invoke-RedirectedProcess -FilePath 'ffprobe' -Arguments @(
        '-v', 'error',
        '-show_format',
        '-show_streams',
        '-of', 'json',
        $MediaPath
    ) -WorkingDirectory $RepoRoot -TempPrefix $TempPrefix

    if ($res.exit_code -ne 0) {
        throw "ffprobe failed on $MediaPath (exit $($res.exit_code)): $($res.stderr)"
    }
    $parsed = $res.stdout | ConvertFrom-Json
    $vStream = $parsed.streams | Where-Object { $_.codec_type -eq 'video' } | Select-Object -First 1
    return [ordered]@{
        codec_name   = $vStream.codec_name
        profile      = $vStream.profile
        pix_fmt      = $vStream.pix_fmt
        width        = [int]$vStream.width
        height       = [int]$vStream.height
        r_frame_rate = $vStream.r_frame_rate
        nb_frames    = if ($vStream.nb_frames) { [int]$vStream.nb_frames } else { $null }
        duration_sec = if ($vStream.duration) { [double]$vStream.duration } else { [double]$parsed.format.duration }
        bit_rate     = if ($vStream.bit_rate) { [int64]$vStream.bit_rate } else { [int64]$parsed.format.bit_rate }
        format_name  = $parsed.format.format_name
        file_bytes   = [int64](Get-Item $MediaPath).Length
    }
}

function Get-StatsSummary {
    param([double[]]$Values)
    $measure = $Values | Measure-Object -Average -Minimum -Maximum
    return [ordered]@{
        count    = [int]$measure.Count
        mean     = [math]::Round([double]$measure.Average, 2)
        min      = [math]::Round([double]$measure.Minimum, 2)
        max      = [math]::Round([double]$measure.Maximum, 2)
    }
}

function Parse-CargoTestSummary {
    param([string]$Text)
    $lines = $Text -split "`r?`n" | Where-Object { $_ -match '^test result:' }
    $suites = @()
    $totalPassed = 0
    $totalFailed = 0
    foreach ($line in $lines) {
        if ($line -match '(\d+)\s+passed;\s+(\d+)\s+failed;\s+(\d+)\s+ignored') {
            $p = [int]$Matches[1]
            $f = [int]$Matches[2]
            $ig = [int]$Matches[3]
            $totalPassed += $p
            $totalFailed += $f
            $suites += [ordered]@{
                raw     = $line.Trim()
                passed  = $p
                failed  = $f
                ignored = $ig
            }
        }
    }
    return [ordered]@{
        total_passed = $totalPassed
        total_failed = $totalFailed
        suites       = $suites
    }
}

if (-not (Test-Path $TargetDir)) {
    New-Item -ItemType Directory -Force -Path $TargetDir | Out-Null
}
if (Test-Path $BenchTmp) {
    Remove-Item -Recurse -Force $BenchTmp
}
New-Item -ItemType Directory -Force -Path $BenchTmp | Out-Null

try {
    Write-Host '=== [1/6] Collecting environment metadata ==='
    $osInfo = Get-CimInstance Win32_OperatingSystem | Select-Object -First 1
    $cpuInfo = Get-CimInstance Win32_Processor | Select-Object -First 1
    $gpuInfo = Get-CimInstance Win32_VideoController | Select-Object -First 1

    $rustcVer = (& rustc --version) -join ''
    $cargoVer = (& cargo --version) -join ''
    $ffmpegVer = ((& ffmpeg -version) | Select-Object -First 1)
    $ffprobeVer = ((& ffprobe -version) | Select-Object -First 1)

    $envObj = [ordered]@{
        timestamp_utc = (Get-Date).ToUniversalTime().ToString('o')
        os            = [ordered]@{
            caption      = $osInfo.Caption
            version      = $osInfo.Version
            architecture = $osInfo.OSArchitecture
        }
        cpu           = [ordered]@{
            name              = $cpuInfo.Name
            cores             = [int]$cpuInfo.NumberOfCores
            logical_processors = [int]$cpuInfo.NumberOfLogicalProcessors
        }
        gpu           = [ordered]@{
            name           = $gpuInfo.Name
            driver_version = $gpuInfo.DriverVersion
            adapter_ram    = [int64]$gpuInfo.AdapterRAM
        }
        rustc         = $rustcVer
        cargo         = $cargoVer
        ffmpeg        = $ffmpegVer
        ffprobe       = $ffprobeVer
    }

    Write-Host '=== [2/6] Cargo build & test verification ==='
    $buildInfo = [ordered]@{ skipped = [bool]$SkipBuild }
    if (-not $SkipBuild) {
        $buildRes = Invoke-RedirectedProcess -FilePath 'cargo' -Arguments @('build', '--release') -WorkingDirectory $RepoRoot -TempPrefix 'cargo_build_release'
        if ($buildRes.exit_code -ne 0) {
            throw "cargo build --release failed (exit $($buildRes.exit_code)):`n$($buildRes.stderr)"
        }
        $buildInfo['exit_code'] = $buildRes.exit_code
        $buildInfo['elapsed_sec'] = [math]::Round($buildRes.elapsed_ms / 1000.0, 2)
    }

    $testParallel = Invoke-RedirectedProcess -FilePath 'cargo' -Arguments @('test') -WorkingDirectory $RepoRoot -TempPrefix 'cargo_test_parallel'
    if ($testParallel.exit_code -ne 0) {
        throw "cargo test failed (exit $($testParallel.exit_code)):`n$($testParallel.stdout)`n$($testParallel.stderr)"
    }
    $testSingle = Invoke-RedirectedProcess -FilePath 'cargo' -Arguments @('test', '--', '--test-threads=1') -WorkingDirectory $RepoRoot -TempPrefix 'cargo_test_single'
    if ($testSingle.exit_code -ne 0) {
        throw "cargo test -- --test-threads=1 failed (exit $($testSingle.exit_code)):`n$($testSingle.stdout)`n$($testSingle.stderr)"
    }

    $testsObj = [ordered]@{
        default_multithreaded = [ordered]@{
            exit_code   = $testParallel.exit_code
            elapsed_sec = [math]::Round($testParallel.elapsed_ms / 1000.0, 2)
            summary     = Parse-CargoTestSummary -Text $testParallel.stdout
        }
        single_threaded       = [ordered]@{
            exit_code   = $testSingle.exit_code
            elapsed_sec = [math]::Round($testSingle.elapsed_ms / 1000.0, 2)
            summary     = Parse-CargoTestSummary -Text $testSingle.stdout
        }
    }

    $exePath = Join-Path $RepoRoot 'target\release\oxidereel.exe'
    if (-not (Test-Path $exePath)) {
        throw "Missing release binary at $exePath"
    }

    Write-Host '=== [3/6] Single-frame N=3 benchmark (frame 45 & frame 0) ==='
    $demoFilm = Join-Path $RepoRoot 'examples\demo_film.json'
    $frameBenchResults = [ordered]@{}

    foreach ($frameIdx in @(45, 0)) {
        $runs = @()
        $engineMsList = @()
        $wallMsList = @()
        $hashes = @()

        for ($r = 1; $r -le 3; $r++) {
            $outPng = Join-Path $BenchTmp "demo_f${frameIdx}_r${r}.png"
            $res = Invoke-RedirectedProcess -FilePath $exePath -Arguments @('frame', $demoFilm, $frameIdx.ToString(), '-o', $outPng) -WorkingDirectory $RepoRoot -TempPrefix "frame_${frameIdx}_r${r}"
            if ($res.exit_code -ne 0) {
                throw "oxidereel frame $frameIdx run $r failed: $($res.stderr)"
            }
            $engineMs = $null
            if ($res.stdout -match 'rendered in ([0-9.]+) ms') {
                $engineMs = [double]$Matches[1]
            } else {
                throw "Could not parse engine render ms from stdout: $($res.stdout)"
            }
            $hash = (Get-FileHash -Path $outPng -Algorithm SHA256).Hash
            $sizeBytes = [int64](Get-Item $outPng).Length

            $engineMsList += $engineMs
            $wallMsList += $res.elapsed_ms
            $hashes += $hash

            $runs += [ordered]@{
                run               = $r
                label             = if ($r -eq 1) { 'cold' } else { 'repeat' }
                engine_render_ms  = $engineMs
                cli_wall_clock_ms = $res.elapsed_ms
                file_bytes        = $sizeBytes
                sha256            = $hash
            }
        }

        $uniqueHashes = @($hashes | Select-Object -Unique)
        $repeatEngine = @($engineMsList[1..2])
        $repeatWall = @($wallMsList[1..2])

        $frameBenchResults["frame_$frameIdx"] = [ordered]@{
            frame_idx                 = $frameIdx
            resolution                = '1920x1080'
            runs                      = $runs
            cold_run_1                = [ordered]@{
                engine_render_ms  = $engineMsList[0]
                cli_wall_clock_ms = $wallMsList[0]
            }
            repeat_runs_2_to_3        = [ordered]@{
                engine_render_ms  = Get-StatsSummary -Values $repeatEngine
                cli_wall_clock_ms = Get-StatsSummary -Values $repeatWall
            }
            overall_engine_render_ms  = Get-StatsSummary -Values $engineMsList
            overall_cli_wall_clock_ms = Get-StatsSummary -Values $wallMsList
            deterministic_sha256_match = ($uniqueHashes.Count -eq 1)
            sha256                    = $uniqueHashes[0]
        }
    }

    Write-Host '=== [4/6] 1080p full MP4 streaming benchmark (369 frames) ==='
    $out1080Mp4 = Join-Path $BenchTmp 'demo_1080p.mp4'
    $res1080 = Invoke-RedirectedProcess -FilePath $exePath -Arguments @('render', $demoFilm, '-o', $out1080Mp4) -WorkingDirectory $RepoRoot -TempPrefix 'render_1080p'
    if ($res1080.exit_code -ne 0) {
        throw "1080p render failed: $($res1080.stderr)"
    }
    $stream1080Sec = $null
    $stream1080Fps = $null
    if ($res1080.stdout -match 'Streamed\s+\d+\s+frames\s+to\s+.+?\s+in\s+([0-9.]+)s\s+\(([0-9.]+)\s+fps') {
        $stream1080Sec = [double]$Matches[1]
        $stream1080Fps = [double]$Matches[2]
    }
    $probe1080 = Get-FfprobeStreamInfo -MediaPath $out1080Mp4 -TempPrefix 'ffprobe_1080p'
    $cli1080Sec = [math]::Round($res1080.elapsed_ms / 1000.0, 3)

    $bench1080 = [ordered]@{
        film_path           = 'examples/demo_film.json'
        target_duration_sec = 12.3
        expected_frames     = 369
        engine_stream_sec   = $stream1080Sec
        engine_achieved_fps = $stream1080Fps
        cli_wall_clock_sec  = $cli1080Sec
        cli_effective_fps   = [math]::Round(369.0 / [math]::Max($cli1080Sec, 0.001), 2)
        realtime_factor     = if ($stream1080Sec -gt 0) { [math]::Round(12.3 / $stream1080Sec, 2) } else { $null }
        ffprobe             = $probe1080
    }

    Write-Host '=== [5/6] 720p short MP4 streaming benchmark (90 frames) ==='
    $short720JsonPath = Join-Path $BenchTmp 'short_720p.json'
    $short720Obj = [ordered]@{
        title        = 'OxideReel 720p Bench'
        width        = 1280
        height       = 720
        fps          = 30
        crt_strength = 0.5
        scenes       = @(
            [ordered]@{
                id       = 's1'
                duration = 1.0
                shader   = 'crystal_field'
                overlays = @(@{ text = '720P BENCH'; x = 0.5; y = 0.5; size = 64; start = 0.1; end = 0.9 })
            },
            [ordered]@{
                id       = 's2'
                duration = 1.0
                shader   = 'speed_beam'
                overlays = @(@{ text = 'STREAM TEST'; x = 0.5; y = 0.5; size = 56; start = 0.1; end = 0.9 })
            },
            [ordered]@{
                id       = 's3'
                duration = 1.0
                shader   = 'prism_split'
                overlays = @()
            }
        )
    }
    Write-Utf8NoBom -Path $short720JsonPath -Content ($short720Obj | ConvertTo-Json -Depth 10)

    $out720Mp4 = Join-Path $BenchTmp 'short_720p.mp4'
    $res720 = Invoke-RedirectedProcess -FilePath $exePath -Arguments @('render', $short720JsonPath, '-o', $out720Mp4) -WorkingDirectory $RepoRoot -TempPrefix 'render_720p'
    if ($res720.exit_code -ne 0) {
        throw "720p render failed: $($res720.stderr)"
    }
    $stream720Sec = $null
    $stream720Fps = $null
    if ($res720.stdout -match 'Streamed\s+\d+\s+frames\s+to\s+.+?\s+in\s+([0-9.]+)s\s+\(([0-9.]+)\s+fps') {
        $stream720Sec = [double]$Matches[1]
        $stream720Fps = [double]$Matches[2]
    }
    $probe720 = Get-FfprobeStreamInfo -MediaPath $out720Mp4 -TempPrefix 'ffprobe_720p'
    $cli720Sec = [math]::Round($res720.elapsed_ms / 1000.0, 3)

    $bench720 = [ordered]@{
        resolution          = '1280x720'
        target_duration_sec = 3.0
        expected_frames     = 90
        engine_stream_sec   = $stream720Sec
        engine_achieved_fps = $stream720Fps
        cli_wall_clock_sec  = $cli720Sec
        cli_effective_fps   = [math]::Round(90.0 / [math]::Max($cli720Sec, 0.001), 2)
        realtime_factor     = if ($stream720Sec -gt 0) { [math]::Round(3.0 / $stream720Sec, 2) } else { $null }
        ffprobe             = $probe720
    }

    Write-Host '=== [6/6] MCP stdio round-trip benchmark ==='
    $mcpShortJson = Join-Path $BenchTmp 'mcp_short.json'
    $mcpShortObj = [ordered]@{
        title        = 'MCP Bench Short'
        width        = 320
        height       = 180
        fps          = 15
        crt_strength = 0.35
        scenes       = @(
            [ordered]@{
                id       = 'm1'
                duration = 1.0
                shader   = 'shield_block'
                overlays = @(@{ text = 'MCP'; x = 0.5; y = 0.5; size = 32; start = 0.0; end = 1.0 })
            }
        )
    }
    Write-Utf8NoBom -Path $mcpShortJson -Content ($mcpShortObj | ConvertTo-Json -Depth 10)
    $mcpPng = Join-Path $BenchTmp 'mcp_frame.png'
    $mcpMp4 = Join-Path $BenchTmp 'mcp_render.mp4'

    $mcpRequests = @(
        (@{ jsonrpc = '2.0'; id = 1; method = 'initialize'; params = @{} } | ConvertTo-Json -Depth 10 -Compress),
        (@{ jsonrpc = '2.0'; id = 2; method = 'tools/list'; params = @{} } | ConvertTo-Json -Depth 10 -Compress),
        (@{ jsonrpc = '2.0'; id = 3; method = 'tools/call'; params = @{ name = 'oxidereel_validate'; arguments = @{ film_path = $demoFilm } } } | ConvertTo-Json -Depth 10 -Compress),
        (@{ jsonrpc = '2.0'; id = 4; method = 'tools/call'; params = @{ name = 'oxidereel_frame'; arguments = @{ film_path = $mcpShortJson; frame = 5; out_path = $mcpPng } } } | ConvertTo-Json -Depth 10 -Compress),
        (@{ jsonrpc = '2.0'; id = 5; method = 'tools/call'; params = @{ name = 'oxidereel_render'; arguments = @{ film_path = $mcpShortJson; out_path = $mcpMp4 } } } | ConvertTo-Json -Depth 10 -Compress)
    )

    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $exePath
    $psi.Arguments = 'mcp'
    $psi.WorkingDirectory = $RepoRoot
    $psi.UseShellExecute = $false
    $psi.RedirectStandardInput = $true
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.StandardOutputEncoding = [System.Text.Encoding]::UTF8
    $psi.StandardErrorEncoding = [System.Text.Encoding]::UTF8

    $mcpSw = [System.Diagnostics.Stopwatch]::StartNew()
    $mcpProc = [System.Diagnostics.Process]::Start($psi)
    $stdinWriter = New-Object System.IO.StreamWriter($mcpProc.StandardInput.BaseStream, $Utf8NoBom)
    foreach ($reqLine in $mcpRequests) {
        $stdinWriter.WriteLine($reqLine)
    }
    $stdinWriter.Flush()
    $stdinWriter.Close()

    $mcpStdout = $mcpProc.StandardOutput.ReadToEnd()
    $mcpStderr = $mcpProc.StandardError.ReadToEnd()
    $mcpProc.WaitForExit()
    $mcpSw.Stop()

    if ($mcpProc.ExitCode -ne 0) {
        throw "MCP process failed (exit $($mcpProc.ExitCode)): $mcpStderr"
    }

    $mcpLines = $mcpStdout -split "`r?`n" | Where-Object { $_.Trim() -ne '' }
    $mcpParsed = @{}
    foreach ($line in $mcpLines) {
        $obj = $line | ConvertFrom-Json
        $mcpParsed[[int]$obj.id] = $obj
    }

    $mcpValidateData = $mcpParsed[3].result.content[0].text | ConvertFrom-Json
    $mcpFrameData = $mcpParsed[4].result.content[0].text | ConvertFrom-Json
    $mcpRenderData = $mcpParsed[5].result.content[0].text | ConvertFrom-Json
    $mcpProbe = Get-FfprobeStreamInfo -MediaPath $mcpMp4 -TempPrefix 'ffprobe_mcp'

    $mcpBench = [ordered]@{
        round_trip_wall_clock_ms = [math]::Round($mcpSw.Elapsed.TotalMilliseconds, 2)
        response_count           = $mcpLines.Count
        protocol_version         = $mcpParsed[1].result.protocolVersion
        tools                    = @($mcpParsed[2].result.tools | ForEach-Object { $_.name })
        validate_result          = $mcpValidateData
        frame_result             = $mcpFrameData
        frame_png_bytes          = [int64](Get-Item $mcpPng).Length
        render_result            = $mcpRenderData
        render_ffprobe           = $mcpProbe
    }

    Write-Host '=== [7/7] v0.2.0 feature benchmarks (contact-sheet, shard+merge, loudness) ==='
    $sheetPath = Join-Path $BenchTmp 'demo_contact_sheet.png'
    $sheetRes = Invoke-RedirectedProcess -FilePath $exePath -Arguments @('contact-sheet', $demoFilm, '-o', $sheetPath, '--cols', '4', '--rows', '2', '--thumb-width', '320') -WorkingDirectory $RepoRoot -TempPrefix 'v02_contact_sheet'
    if ($sheetRes.exit_code -ne 0) {
        throw "contact-sheet benchmark failed: $($sheetRes.stderr)"
    }

    $shard0Path = Join-Path $BenchTmp 'bench_shard0.mp4'
    $shard1Path = Join-Path $BenchTmp 'bench_shard1.mp4'
    $mergedPath = Join-Path $BenchTmp 'bench_merged.mp4'
    $s0Res = Invoke-RedirectedProcess -FilePath $exePath -Arguments @('shard', $short720JsonPath, '--start-frame', '0', '--end-frame', '45', '-o', $shard0Path) -WorkingDirectory $RepoRoot -TempPrefix 'v02_shard0'
    if ($s0Res.exit_code -ne 0) {
        throw "shard0 benchmark failed: $($s0Res.stderr)"
    }
    $s1Res = Invoke-RedirectedProcess -FilePath $exePath -Arguments @('shard', $short720JsonPath, '--start-frame', '45', '--end-frame', '90', '-o', $shard1Path) -WorkingDirectory $RepoRoot -TempPrefix 'v02_shard1'
    if ($s1Res.exit_code -ne 0) {
        throw "shard1 benchmark failed: $($s1Res.stderr)"
    }
    $mergeRes = Invoke-RedirectedProcess -FilePath $exePath -Arguments @('merge', $shard0Path, $shard1Path, '-o', $mergedPath) -WorkingDirectory $RepoRoot -TempPrefix 'v02_merge'
    if ($mergeRes.exit_code -ne 0) {
        throw "merge benchmark failed: $($mergeRes.stderr)"
    }
    $mergedProbe = Get-FfprobeStreamInfo -MediaPath $mergedPath -TempPrefix 'ffprobe_v02_merged'
    if ($mergedProbe.nb_frames -ne 90) {
        throw "sharded merge nb_frames mismatch: expected 90, got $($mergedProbe.nb_frames)"
    }

    $toneWav = Join-Path $BenchTmp 'bench_tone.wav'
    $toneRes = Invoke-RedirectedProcess -FilePath 'ffmpeg' -Arguments @('-y', '-v', 'error', '-f', 'lavfi', '-i', 'sine=frequency=1000:duration=2:sample_rate=48000', '-ac', '2', '-af', 'volume=0.25', $toneWav) -WorkingDirectory $RepoRoot -TempPrefix 'v02_gen_wav'
    if ($toneRes.exit_code -ne 0) {
        throw "ffmpeg tone generation failed: $($toneRes.stderr)"
    }
    $loudRes = Invoke-RedirectedProcess -FilePath $exePath -Arguments @('loudness', $toneWav, '--target-lufs', '-14.0') -WorkingDirectory $RepoRoot -TempPrefix 'v02_loudness'
    if ($loudRes.exit_code -ne 0) {
        throw "loudness benchmark failed: $($loudRes.stderr)"
    }
    $loudData = $loudRes.stdout | ConvertFrom-Json

    $v02Bench = [ordered]@{
        contact_sheet_ms     = $sheetRes.elapsed_ms
        contact_sheet_bytes  = [int64](Get-Item $sheetPath).Length
        shard_0_ms           = $s0Res.elapsed_ms
        shard_1_ms           = $s1Res.elapsed_ms
        merge_ms             = $mergeRes.elapsed_ms
        merged_ffprobe       = $mergedProbe
        loudness_ms          = $loudRes.elapsed_ms
        loudness_lufs        = $loudData.integrated_lufs
        loudness_true_peak   = $loudData.true_peak_dbtp
    }

    $report = [ordered]@{
        schema_version   = '1.0'
        environment      = $envObj
        release_build    = $buildInfo
        cargo_tests      = $testsObj
        single_frame_n3  = $frameBenchResults
        render_1080p_mp4 = $bench1080
        render_720p_mp4  = $bench720
        mcp_stdio        = $mcpBench
        v02_features     = $v02Bench
    }

    $jsonReport = $report | ConvertTo-Json -Depth 10
    Write-Utf8NoBom -Path $ReportPath -Content $jsonReport
    Write-Host "Benchmark report written to: $ReportPath"
}
finally {
    if (Test-Path $BenchTmp) {
        Remove-Item -Recurse -Force $BenchTmp -ErrorAction SilentlyContinue
    }
}
