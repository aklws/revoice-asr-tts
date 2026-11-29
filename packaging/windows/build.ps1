param(
    [string]$AppVersion = "",
    [switch]$NoUpx,
    [switch]$NoBundledFfmpeg,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = (Resolve-Path (Join-Path $scriptDir "..\..")).Path
$pyprojectPath = Join-Path $repoRoot "pyproject.toml"
$venvDir = Join-Path $repoRoot ".venv"
$venvPython = Join-Path $venvDir "Scripts\python.exe"
$helperScript = Join-Path $scriptDir "build_cython_bundle.py"
$entryScript = Join-Path $repoRoot "main.py"
$launcherName = "Launch-Revoice-ASR-TTS.bat"
$distRoot = Join-Path $repoRoot "dist"
$buildRoot = Join-Path $repoRoot "build\cython_bundle"
$compiledRoot = Join-Path $buildRoot "compiled"
$compiledBuildRoot = Join-Path $buildRoot "cython_build"
$appIcon = Join-Path $repoRoot "ui\assets\revoice_asr_tts.ico"
$appIconPng = Join-Path $repoRoot "ui\assets\revoice_asr_tts.png"
$projectReadmeZh = Join-Path $repoRoot "README.md"
$projectReadmeEn = Join-Path $repoRoot "README.en-US.md"
$pyprojectSource = Join-Path $repoRoot "pyproject.toml"
$uvLockSource = Join-Path $repoRoot "uv.lock"
$envExampleSource = Join-Path $repoRoot ".env.example"
$assetDir = Join-Path $repoRoot "asset"
$assetExcludeFiles = @("*.mp3", "*.wav", "*.ogg", "*.flac", "*.m4a", "*.aac", "*.wma","*.mp4")
$binRoot = Join-Path $repoRoot "bin"
$ffmpegDir = Join-Path $binRoot "ffmpeg"
$flashAttnDir = Join-Path $binRoot "flash_attn"
$ggufRuntimeDir = Join-Path $binRoot "fun-asr-gguf"
$cudaArchiveNames = @(
    "llama-b7798-bin-win-cuda-12.4-x64.zip",
    "cudart-llama-bin-win-cuda-12.4-x64.zip"
)
$uvLocalExe = Join-Path $binRoot "uv\uv.exe"
$vendorRoot = Join-Path $repoRoot "vendor"
$upxCommand = Get-Command upx -ErrorAction SilentlyContinue

function Get-AppVersionFromPyProject([string]$filePath) {
    if (-not (Test-Path $filePath)) {
        throw "未找到 pyproject.toml: $filePath"
    }

    foreach ($line in Get-Content $filePath -Encoding UTF8) {
        if ($line -match '^\s*version\s*=\s*"([^"]+)"\s*$') {
            return $Matches[1]
        }
    }

    throw "无法从 pyproject.toml 解析版本号: $filePath"
}

if ([string]::IsNullOrWhiteSpace($AppVersion)) {
    $AppVersion = Get-AppVersionFromPyProject $pyprojectPath
}

$packageName = "Revoice-ASR-TTS-v$AppVersion"
$packageDir = Join-Path $distRoot $packageName

function Stop-ProcessesInDirectory([string]$targetDir) {
    if (-not (Test-Path $targetDir)) {
        return
    }

    $normalizedTarget = [System.IO.Path]::GetFullPath($targetDir).TrimEnd('\') + '\'
    $lockedProcesses = Get-Process | Where-Object {
        try {
            $processPath = $_.Path
            if (-not $processPath) {
                return $false
            }
            return [System.IO.Path]::GetFullPath($processPath).StartsWith($normalizedTarget, [System.StringComparison]::OrdinalIgnoreCase)
        } catch {
            return $false
        }
    }

    foreach ($process in $lockedProcesses) {
        Write-Host "Stopping running packaged app: $($process.Name) (PID=$($process.Id))"
        Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
    }

    if ($lockedProcesses) {
        Start-Sleep -Milliseconds 500
    }
}

function Remove-DirectorySafely([string]$targetDir) {
    if (-not (Test-Path $targetDir)) {
        return
    }

    Stop-ProcessesInDirectory $targetDir

    try {
        Remove-Item $targetDir -Recurse -Force
    } catch {
        throw "无法删除目录 '$targetDir'。请确认其中的 exe、dll 或日志文件没有被占用，然后重试。原始错误: $($_.Exception.Message)"
    }
}

function Invoke-RobocopyCopy(
    [string]$sourceDir,
    [string]$targetDir,
    [string[]]$excludeDirs = @(),
    [string[]]$excludeFiles = @()
) {
    if (-not (Test-Path $sourceDir)) {
        throw "复制源目录不存在: $sourceDir"
    }

    New-Item -ItemType Directory -Force -Path $targetDir | Out-Null

    $robocopyArgs = @(
        $sourceDir,
        $targetDir,
        "/E",
        "/R:1",
        "/W:1",
        "/NFL",
        "/NDL",
        "/NJH",
        "/NJS",
        "/NP"
    )

    if ($excludeDirs.Count -gt 0) {
        $robocopyArgs += "/XD"
        $robocopyArgs += $excludeDirs
    }
    if ($excludeFiles.Count -gt 0) {
        $robocopyArgs += "/XF"
        $robocopyArgs += $excludeFiles
    }

    & robocopy @robocopyArgs | Out-Host
    $exitCode = $LASTEXITCODE
    if ($exitCode -ge 8) {
        throw "robocopy 复制失败，退出码: $exitCode (source=$sourceDir target=$targetDir)"
    }
}

function Copy-FileIfExists([string]$sourcePath, [string]$targetPath) {
    if (-not (Test-Path $sourcePath)) {
        return
    }

    $targetParent = Split-Path -Parent $targetPath
    if ($targetParent) {
        New-Item -ItemType Directory -Force -Path $targetParent | Out-Null
    }
    Copy-Item -Path $sourcePath -Destination $targetPath -Force
}

function Write-LauncherScript([string]$launcherPath) {
    # Launcher template lives in the repo next to this script so there is a
    # single source of truth. The template expects a bundled uv.exe next to
    # the launcher (%APP_ROOT%\uv.exe) and falls back to system uv when absent.
    $template = Join-Path $scriptDir $launcherName
    if (-not (Test-Path $template)) {
        throw "未找到启动脚本模板: $template"
    }
    Copy-Item -Path $template -Destination $launcherPath -Force
}

function Test-UpxSafeTarget([string]$filePath) {
    $fileName = [System.IO.Path]::GetFileName($filePath)
    $normalizedPath = $filePath.Replace('/', '\')
    $extension = [System.IO.Path]::GetExtension($fileName).ToLowerInvariant()

    if ($extension -notin @(".exe", ".dll", ".pyd")) {
        return $false
    }

    $blockedNamePatterns = @(
        "python*.dll",
        "vcruntime*.dll",
        "msvcp*.dll",
        "ucrtbase.dll",
        "api-ms-win-*.dll",
        "torch*.dll",
        "torch_*.pyd",
        "c10*.dll",
        "fbgemm*.dll",
        "libiomp*.dll",
        "cud*.dll",
        "cu*.dll",
        "nv*.dll",
        "Qt6*.dll",
        "PySide6*.pyd",
        "shiboken6*.pyd",
        "numpy*.pyd",
        "pandas*.pyd",
        "pyarrow*.pyd",
        "arrow*.dll",
        "parquet*.dll",
        "opencv*.dll",
        "ffmpeg*.exe",
        "uv.exe"
    )
    foreach ($pattern in $blockedNamePatterns) {
        if ($fileName -like $pattern) {
            return $false
        }
    }

    $blockedPathFragments = @(
        "\bin\ffmpeg\"
    )
    foreach ($fragment in $blockedPathFragments) {
        if ($normalizedPath.IndexOf($fragment, [System.StringComparison]::OrdinalIgnoreCase) -ge 0) {
            return $false
        }
    }

    return $true
}

function Invoke-UpxCompression([string]$targetDir, [string]$upxExePath) {
    if (-not (Test-Path $targetDir)) {
        throw "UPX 压缩目标目录不存在: $targetDir"
    }

    $allFiles = Get-ChildItem -Path $targetDir -Recurse -File
    $candidates = @($allFiles | Where-Object { Test-UpxSafeTarget $_.FullName })
    if (-not $candidates) {
        Write-Host "UPX post-pack skipped: no safe candidates found."
        return
    }

    Write-Host "Running UPX --best --lzma on $($candidates.Count) files ..."
    $compressedCount = 0
    $skippedCount = 0

    foreach ($candidate in $candidates) {
        $previousErrorActionPreference = $ErrorActionPreference
        try {
            $ErrorActionPreference = "Continue"
            $upxOutput = (& $upxExePath --best --lzma $candidate.FullName 2>&1 | Out-String)
            $upxExitCode = $LASTEXITCODE
        } finally {
            $ErrorActionPreference = $previousErrorActionPreference
        }

        if ($upxExitCode -eq 0) {
            $compressedCount += 1
        } elseif ($upxOutput -match "AlreadyPackedException|NotCompressibleException") {
            $skippedCount += 1
        } else {
            $skippedCount += 1
            Write-Warning "UPX skipped or failed for $($candidate.FullName)"
        }
    }

    Write-Host "UPX post-pack completed. compressed=$compressedCount skipped=$skippedCount"
}

Write-Host "Building $packageName with Cython bundle packaging ..."

if (-not (Test-Path $venvPython)) {
    throw "未找到虚拟环境 Python: $venvPython"
}
if (-not (Test-Path $helperScript)) {
    throw "未找到 Cython 打包 helper: $helperScript"
}
if (-not (Test-Path $entryScript)) {
    throw "入口脚本不存在: $entryScript"
}

Remove-DirectorySafely $packageDir
Remove-DirectorySafely $buildRoot

New-Item -ItemType Directory -Force -Path $distRoot | Out-Null
New-Item -ItemType Directory -Force -Path $buildRoot | Out-Null

if (-not (Test-Path $appIcon) -and (Test-Path $appIconPng)) {
    Write-Host "Generating Windows icon from $appIconPng ..."
    & $venvPython -c "from PIL import Image; from pathlib import Path; src=Path(r'$appIconPng'); dst=Path(r'$appIcon'); dst.parent.mkdir(parents=True, exist_ok=True); Image.open(src).convert('RGBA').save(dst, format='ICO', sizes=[(256,256),(128,128),(64,64),(48,48),(32,32),(16,16)])"
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to generate Windows icon: $appIcon"
    }
}

$helperArgs = @(
    $helperScript,
    "--repo-root", $repoRoot,
    "--output-root", $compiledRoot,
    "--build-root", $compiledBuildRoot
)
if ($DryRun) {
    $helperArgs += "--dry-run"
}

Write-Host "Compiling local packages into pyd modules ..."
& $venvPython @helperArgs
if ($LASTEXITCODE -ne 0) {
    throw "Cython bundle build failed with exit code $LASTEXITCODE"
}

if ($DryRun) {
    Write-Host "Dry run enabled. Skipping runtime copy and installer payload assembly."
    return
}

New-Item -ItemType Directory -Force -Path $packageDir | Out-Null

Write-Host "Copying compiled application payload ..."
Invoke-RobocopyCopy $compiledRoot $packageDir @("__pycache__", "cy", "tmp", "build")

Copy-FileIfExists $entryScript (Join-Path $packageDir "main.py")
Copy-FileIfExists $projectReadmeZh (Join-Path $packageDir "README.md")
Copy-FileIfExists $projectReadmeEn (Join-Path $packageDir "README.en-US.md")
Copy-FileIfExists $pyprojectSource (Join-Path $packageDir "pyproject.toml")
Copy-FileIfExists $uvLockSource (Join-Path $packageDir "uv.lock")
Copy-FileIfExists $envExampleSource (Join-Path $packageDir ".env.example")

if ($NoBundledFfmpeg) {
    Write-Host "Skipping bundled ffmpeg copy because -NoBundledFfmpeg was specified."
} elseif (Test-Path $ffmpegDir) {
    Invoke-RobocopyCopy $ffmpegDir (Join-Path $packageDir "bin\ffmpeg") @("__pycache__")
} else {
    Write-Warning "默认需要打包本地 ffmpeg，但未找到目录: $ffmpegDir"
}
if (Test-Path $flashAttnDir) {
    Invoke-RobocopyCopy $flashAttnDir (Join-Path $packageDir "bin\flash_attn") @("__pycache__")
}

# FunASR GGUF 的 CUDA 运行时：ensure_runtime_binaries() 依赖这些文件，
# 缺失时打包版会静默回退到 vendor 自带的 CPU/Vulkan llama.cpp。
if (Test-Path $ggufRuntimeDir) {
    Write-Host "Copying bundled llama.cpp CUDA runtime ..."
    Invoke-RobocopyCopy $ggufRuntimeDir (Join-Path $packageDir "bin\fun-asr-gguf") @("__pycache__")
} else {
    Write-Warning "未找到 llama.cpp CUDA 运行时目录: $ggufRuntimeDir"
}
foreach ($cudaArchiveName in $cudaArchiveNames) {
    $cudaArchivePath = Join-Path $binRoot $cudaArchiveName
    if (-not (Test-Path $cudaArchivePath)) {
        throw "未找到 llama.cpp CUDA 运行时压缩包: $cudaArchivePath（缺失会导致打包版回退到 CPU/Vulkan）"
    }
    Copy-FileIfExists $cudaArchivePath (Join-Path $packageDir "bin\$cudaArchiveName")
}

if (Test-Path $assetDir) {
    Invoke-RobocopyCopy $assetDir (Join-Path $packageDir "asset") @("__pycache__") $assetExcludeFiles
} else {
    New-Item -ItemType Directory -Force -Path (Join-Path $packageDir "asset") | Out-Null
}
if (Test-Path $vendorRoot) {
    Invoke-RobocopyCopy $vendorRoot (Join-Path $packageDir "vendor") @("__pycache__", "build", ".git", ".ipynb_checkpoints")
}

$outputsDir = Join-Path $packageDir "outputs"
$checkpointsDir = Join-Path $packageDir "checkpoints"
$logsDir = Join-Path $packageDir "logs"
$launcherPath = Join-Path $packageDir $launcherName

New-Item -ItemType Directory -Force -Path $outputsDir | Out-Null
New-Item -ItemType Directory -Force -Path $checkpointsDir | Out-Null
New-Item -ItemType Directory -Force -Path $logsDir | Out-Null
Write-LauncherScript $launcherPath

$packageUvExe = Join-Path $packageDir "uv.exe"
$uvSource = $null
if (Test-Path $uvLocalExe) {
    $uvSource = $uvLocalExe
} else {
    $uvCommand = Get-Command uv -ErrorAction SilentlyContinue
    if ($uvCommand -and (Test-Path $uvCommand.Source)) {
        $uvSource = $uvCommand.Source
    }
}
if ($uvSource) {
    Copy-Item -Path $uvSource -Destination $packageUvExe -Force
    Write-Host "Bundled uv executable: $uvSource"
} else {
    Write-Warning "未找到可内置的 uv.exe（已尝试 $uvLocalExe 与 PATH 上的 uv）。启动脚本会退回系统 uv 探测逻辑；建议将 uv.exe 放到 bin\uv\uv.exe 后重新打包。"
}

if (-not (Test-Path $launcherPath)) {
    throw "启动脚本生成失败: $launcherPath"
}
if (-not (Test-Path (Join-Path $packageDir "pyproject.toml"))) {
    throw "pyproject.toml 复制失败: $(Join-Path $packageDir 'pyproject.toml')"
}

if ($NoUpx) {
    Write-Host "Skipping UPX post-pack because -NoUpx was specified."
} elseif ($upxCommand) {
    Invoke-UpxCompression $packageDir $upxCommand.Source
} else {
    Write-Warning "未找到 upx，跳过 post-pack 压缩。"
}

Write-Host "Build completed: $packageDir"

