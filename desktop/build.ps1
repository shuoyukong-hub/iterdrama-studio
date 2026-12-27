param([string]$Python='python',[string]$Compiler='ISCC.exe',[switch]$PortableOnly)
$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
$originalPath=$env:PATH
$originalEncoding=$env:PYTHONUTF8
try {
$env:PYTHONUTF8='1'
$productVersion=& $Python -c "import runpy;print(runpy.run_path('../src/audio_drama/_version.py')['__version__'])"
if($LASTEXITCODE -or $productVersion -notmatch '^\d+\.\d+\.\d+$'){throw "无法取得发行版本"}
$basePython=& $Python -c "import sys;print(sys.base_prefix)"
$native=Join-Path $basePython 'Library/bin'
if(Test-Path $native){$env:PATH="$native;$originalPath"}
# Include the reviewed application files only. Keep user recordings and local catalogs external.
$assetFiles = @(
    'clone_runner.py', 'index_backend.py', 'recognize_runner.py',
    'studio.ico', 'studio.qss', 'voices.json'
)
$assetFiles += 0..5 | ForEach-Object { "cover$_.png" }
$assetFiles += 0..7 | ForEach-Object { "nav$_.png" }
$assetArgs = @('--add-data', '../docs/examples/voice_check.json;assets')
foreach ($name in $assetFiles) {
    $path = Join-Path 'assets' $name
    $file = Get-Item -LiteralPath $path -ErrorAction Stop
    if ($file.PSIsContainer -or ($file.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "Expected a regular application asset: $name"
    }
    $assetArgs += @('--add-data', "assets/$name;assets")
}
& $Python -m PyInstaller --noconfirm --noupx --windowed --onedir --name IterDrama --paths ../src @assetArgs --icon assets/studio.ico --hidden-import win32timezone --collect-data docx --collect-all pypinyin --exclude-module torch --exclude-module librosa --clean --exclude-module PySide6.QtWebEngineCore --log-level WARN main.py
if($LASTEXITCODE){throw "打包失败"}
if (-not $PortableOnly) {
    & $Compiler /Q "/DProductVersion=$productVersion" setup.iss
    if($LASTEXITCODE){throw "安装包编译失败"}
}


} finally {
 $env:PATH=$originalPath
 $env:PYTHONUTF8=$originalEncoding
 Pop-Location
}
