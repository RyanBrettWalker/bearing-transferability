# Download and unpack the 32 Paderborn bearing archives.
# Safe to re-run: skips archives that are already complete and folders already unpacked.
$ProgressPreference = 'SilentlyContinue'
$base = 'https://groups.uni-paderborn.de/kat/BearingDataCenter/'
$root = Join-Path $PSScriptRoot '..\data\paderborn'
$rar  = New-Item -ItemType Directory -Force (Join-Path $root 'rar')
$out  = New-Item -ItemType Directory -Force (Join-Path $root 'raw')
$sz   = 'C:\Program Files\7-Zip\7z.exe'
$ids  = 'K001 K002 K003 K004 K005 K006 KA01 KA03 KA04 KA05 KA06 KA07 KA08 KA09 KA15 KA16 KA22 KA30 KB23 KB24 KB27 KI01 KI03 KI04 KI05 KI07 KI08 KI14 KI16 KI17 KI18 KI21'.Split(' ')
$log = Join-Path $root 'download_log.txt'
foreach ($id in $ids) {
    $f = Join-Path $rar "$id.rar"
    $url = "$base$id.rar"
    $expected = [int64](Invoke-WebRequest $url -Method Head -UseBasicParsing -TimeoutSec 60).Headers['Content-Length']
    if (-not (Test-Path $f) -or (Get-Item $f).Length -ne $expected) {
        for ($try = 1; $try -le 3; $try++) {
            try { Invoke-WebRequest $url -OutFile $f -UseBasicParsing -TimeoutSec 1800; break }
            catch { Add-Content $log "$id download attempt $try failed: $($_.Exception.Message)" }
        }
    }
    if ((Get-Item $f -ErrorAction SilentlyContinue).Length -ne $expected) { Add-Content $log "$id INCOMPLETE"; continue }
    if (-not (Test-Path (Join-Path $out $id))) {
        & $sz x $f "-o$out" -y | Out-Null
        if ($LASTEXITCODE -ne 0) { Add-Content $log "$id unpack failed ($LASTEXITCODE)"; continue }
    }
    $n = (Get-ChildItem (Join-Path $out $id) -Filter *.mat -ErrorAction SilentlyContinue).Count
    Add-Content $log "$id ok: $n .mat files"
}
Add-Content $log "DONE"
