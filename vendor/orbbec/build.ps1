# 重建 Windows x64 / CPython 3.12 绑定；保留官方原生 DLL。
param([string]$BuildDirectory = (Join-Path $env:TEMP ('frrobot-orbbec-build-' + [guid]::NewGuid())))
$ErrorActionPreference = 'Stop'
$packageDir = $PSScriptRoot
$projectDir = (Resolve-Path (Join-Path $packageDir '../..')).Path
$pythonBin = Join-Path $projectDir '.venv/Scripts/python.exe'
function Run([string]$Command, [string[]]$Arguments) {
    & $Command @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Command failed ($LASTEXITCODE)" }
}
Run $pythonBin @('-I', '-c', 'import sys,platform,struct; assert sys.platform == ''win32'' and sys.version_info[:2] == (3,12) and struct.calcsize(''P'')==8 and platform.machine().lower() in (''amd64'',''x86_64'')')
if (Test-Path -LiteralPath $BuildDirectory) { throw "Build directory already exists: $BuildDirectory" }
New-Item -ItemType Directory -Path $BuildDirectory | Out-Null
$sourceDir = Join-Path $BuildDirectory 'source'
Run git @('clone', '--depth', '1', '--branch', 'v1.3.4', 'https://github.com/orbbec/pyorbbecsdk.git', $sourceDir)
$revision = & git -C $sourceDir rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or $revision -ne '7c8328700110b17ede015ea84b464997a9968744') { throw 'Unexpected source revision' }
$toolsDir = Join-Path $BuildDirectory 'tools'
Run $pythonBin @('-I', '-m', 'venv', $toolsDir)
$toolsPython = Join-Path $toolsDir 'Scripts/python.exe'
Run $toolsPython @('-I', '-m', 'pip', 'install', 'pybind11==2.13.6')
$pybindDir = & $toolsPython -I -m pybind11 --cmakedir
if ($LASTEXITCODE -ne 0) { throw 'Cannot find pybind11' }
# 上游全局使用 GCC 参数；MSVC 使用对应参数并按 UTF-8 读取源码。
$cmakeFile = Join-Path $sourceDir 'CMakeLists.txt'
$content = [IO.File]::ReadAllText($cmakeFile).Replace('-fPIC -O3', '/O2 /utf-8').Replace('-fPIC -g', '/Zi')
[IO.File]::WriteAllText($cmakeFile, $content, [Text.UTF8Encoding]::new($false))
$buildDir = Join-Path $BuildDirectory 'build'
Run cmake @('-S', $sourceDir, '-B', $buildDir, '-A', 'x64', "-DPython3_EXECUTABLE=$pythonBin", "-Dpybind11_DIR=$pybindDir", '-DCMAKE_POLICY_VERSION_MINIMUM=3.5')
Run cmake @('--build', $buildDir, '--config', 'Release', '--parallel', '2')
Run cmake @('--install', $buildDir, '--config', 'Release')
$destination = Join-Path $packageDir 'windows_x64'
New-Item -ItemType Directory -Force -Path $destination | Out-Null
$artifacts = @(Get-ChildItem (Join-Path $sourceDir 'install/lib') -File | Where-Object { $_.Extension -in '.pyd', '.dll' })
if (-not ($artifacts | Where-Object Extension -eq '.pyd')) { throw 'Missing Python extension' }
$artifacts | Copy-Item -Destination $destination
$lines = Get-ChildItem $destination -File | Where-Object { $_.Extension -in '.pyd', '.dll' } | Sort-Object Name | ForEach-Object {
    (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLower() + '  ./' + $_.Name
}
[IO.File]::WriteAllLines((Join-Path $destination 'SHA256SUMS'), $lines, [Text.UTF8Encoding]::new($false))
Push-Location $projectDir
try { Run $pythonBin @('-I', '-c', 'import sys; sys.path.insert(0,''.''); from vendor.orbbec import sdk; print(sdk.__file__)') }
finally { Pop-Location }
Write-Host "Build complete; source and build log retained at $BuildDirectory"
