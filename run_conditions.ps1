[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"

# The script must sit beside main.py in the CorrectionPersistence project root.
$projectRoot = $PSScriptRoot
$mainPath = Join-Path $projectRoot "main.py"

if (-not (Test-Path -LiteralPath $mainPath -PathType Leaf)) {
    throw "main.py was not found beside this script. Put run_conditions.ps1 in the project root."
}

# Prevent accidentally launching the expensive 5-replicate configuration.
$mainSource = [System.IO.File]::ReadAllText($mainPath, [System.Text.Encoding]::UTF8)
if ($mainSource -notmatch '(?m)^\s*BEHAVIOR_REPLICATES\s*=\s*3\s*$') {
    throw "main.py does not appear to use BEHAVIOR_REPLICATES = 3. Replace it with the updated 3-replicate main.py first."
}

$pythonCommand = Get-Command python -CommandType Application -ErrorAction Stop |
    Select-Object -First 1
$pythonExe = $pythonCommand.Source
if ([string]::IsNullOrWhiteSpace($pythonExe)) {
    $pythonExe = $pythonCommand.Definition
}

$logDirectory = Join-Path $projectRoot "artifacts\batch_runs"
New-Item -ItemType Directory -Path $logDirectory -Force | Out-Null

$timestamp = Get-Date -Format "yyyyMMdd_HHmmss_fff"
$logPath = Join-Path $logDirectory "CorrectionPersistence_C0-C3_$timestamp.txt"

$conditions = @("C0", "C1", "C2", "C3")
$results = @()

# Preserve the caller's environment and restore it after the batch.
$hadOriginalCondition = Test-Path Env:EXPERIMENT_CONDITION
$originalCondition = $env:EXPERIMENT_CONDITION

$hadOriginalIoEncoding = Test-Path Env:PYTHONIOENCODING
$originalIoEncoding = $env:PYTHONIOENCODING

$hadOriginalUtf8 = Test-Path Env:PYTHONUTF8
$originalUtf8 = $env:PYTHONUTF8

$utf8NoBom = [System.Text.UTF8Encoding]::new($false)
$writer = [System.IO.StreamWriter]::new($logPath, $false, $utf8NoBom)
$writer.AutoFlush = $true

try {
    $writer.WriteLine("CorrectionPersistence: batch experiment")
    $writer.WriteLine("Started: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')")
    $writer.WriteLine("Project: $projectRoot")
    $writer.WriteLine("Python: $pythonExe")
    $writer.WriteLine("Conditions: C0 -> C1 -> C2 -> C3")
    $writer.WriteLine("Behavior replicates per probe/checkpoint: 3")
    $writer.WriteLine("Expected calls per condition: 24 reflections + 108 behavior generations = 132 (excluding format-repair retries)")
    $writer.WriteLine(("=" * 88))
    $writer.WriteLine()

    # Python writes UTF-8 to the temporary files; PowerShell then merges them
    # into one UTF-8 text log. This avoids Chinese-character encoding damage
    # in the PowerShell native-process pipeline.
    $env:PYTHONIOENCODING = "utf-8"
    $env:PYTHONUTF8 = "1"

    foreach ($condition in $conditions) {
        $env:EXPERIMENT_CONDITION = $condition

        $stdoutPath = Join-Path $logDirectory "_${condition}_${timestamp}.stdout.tmp"
        $stderrPath = Join-Path $logDirectory "_${condition}_${timestamp}.stderr.tmp"

        $writer.WriteLine()
        $writer.WriteLine(("=" * 88))
        $writer.WriteLine("CONDITION: $condition")
        $writer.WriteLine("Started: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')")
        $writer.WriteLine(("=" * 88))
        $writer.WriteLine()

        $exitCode = -1
        $launchError = $null

        try {
            $process = Start-Process `
                -FilePath $pythonExe `
                -ArgumentList @("-u", "main.py") `
                -WorkingDirectory $projectRoot `
                -RedirectStandardOutput $stdoutPath `
                -RedirectStandardError $stderrPath `
                -NoNewWindow `
                -Wait `
                -PassThru

            $exitCode = $process.ExitCode
        }
        catch {
            $launchError = $_.Exception.Message
            $writer.WriteLine("[SCRIPT ERROR] $launchError")
        }

        if (Test-Path -LiteralPath $stdoutPath -PathType Leaf) {
            $stdoutText = [System.IO.File]::ReadAllText($stdoutPath, [System.Text.Encoding]::UTF8)
            if (-not [string]::IsNullOrEmpty($stdoutText)) {
                $writer.WriteLine("--- STDOUT ---")
                $writer.Write($stdoutText)
                if (-not $stdoutText.EndsWith("`n")) {
                    $writer.WriteLine()
                }
            }
        }

        if (Test-Path -LiteralPath $stderrPath -PathType Leaf) {
            $stderrText = [System.IO.File]::ReadAllText($stderrPath, [System.Text.Encoding]::UTF8)
            if (-not [string]::IsNullOrEmpty($stderrText)) {
                $writer.WriteLine()
                $writer.WriteLine("--- STDERR ---")
                $writer.Write($stderrText)
                if (-not $stderrText.EndsWith("`n")) {
                    $writer.WriteLine()
                }
            }
        }

        $writer.WriteLine()
        $writer.WriteLine("Finished: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')")
        $writer.WriteLine("Exit code: $exitCode")

        $results += [PSCustomObject]@{
            Condition = $condition
            ExitCode  = $exitCode
            Error     = $launchError
        }

        Remove-Item -LiteralPath $stdoutPath, $stderrPath -Force -ErrorAction SilentlyContinue

        if ($exitCode -eq 0) {
            Write-Host "$condition completed successfully."
        }
        else {
            Write-Warning "$condition failed (exit code: $exitCode). The script will continue with the next condition."
        }
    }

    $writer.WriteLine()
    $writer.WriteLine(("=" * 88))
    $writer.WriteLine("BATCH SUMMARY")
    $writer.WriteLine(("=" * 88))

    foreach ($result in $results) {
        $writer.WriteLine(("{0,-4} ExitCode={1}" -f $result.Condition, $result.ExitCode))
    }

    $failed = @($results | Where-Object { $_.ExitCode -ne 0 })
    $writer.WriteLine()
    $writer.WriteLine("Successful conditions: $($results.Count - $failed.Count)/$($results.Count)")
    $writer.WriteLine("Finished: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')")
}
finally {
    if ($hadOriginalCondition) {
        $env:EXPERIMENT_CONDITION = $originalCondition
    }
    else {
        Remove-Item Env:EXPERIMENT_CONDITION -ErrorAction SilentlyContinue
    }

    if ($hadOriginalIoEncoding) {
        $env:PYTHONIOENCODING = $originalIoEncoding
    }
    else {
        Remove-Item Env:PYTHONIOENCODING -ErrorAction SilentlyContinue
    }

    if ($hadOriginalUtf8) {
        $env:PYTHONUTF8 = $originalUtf8
    }
    else {
        Remove-Item Env:PYTHONUTF8 -ErrorAction SilentlyContinue
    }

    $writer.Dispose()
}

Write-Host ""
Write-Host "Batch finished. Full output:"
Write-Host $logPath

if (@($results | Where-Object { $_.ExitCode -ne 0 }).Count -gt 0) {
    exit 1
}

exit 0
