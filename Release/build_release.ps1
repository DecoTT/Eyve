<#
    build_release.ps1 - empaqueta Eyve para distribucion.

    Toda la logica vive aqui en vez de en el .bat: los bloques
    `powershell -Command ^` multilinea dentro de un .bat se rompen de formas
    dificiles de diagnosticar (carets + comillas + rutas con espacios), que
    fue exactamente lo que corrompio un build anterior.

    NOTA: sin acentos a proposito. PowerShell 5.1 lee los .ps1 sin BOM como
    ANSI, y los caracteres UTF-8 multibyte rompen el parser.

    Uso:  .\build_release.ps1     (o doble clic en build_release.bat)
#>
$ErrorActionPreference = "Stop"

$Version   = "2.1.11"
$DistName  = "Eyve_$Version"
$Here      = Split-Path -Parent $MyInvocation.MyCommand.Path
$SourceDir = Split-Path -Parent $Here
$DistDir   = Join-Path $Here $DistName
# Nombre de asset FIJO entre versiones: la tienda (secret EYVE_DOWNLOAD_URL y
# lib/eyve.ts) apunta a releases/latest/download/Eyve-2.1-setup.zip. Cambiarlo
# rompe el boton "Descargar" de todos los correos ya enviados. Ver RELEASE.md.
$AssetName = "Eyve-2.1-setup.zip"
$ZipOut    = Join-Path $Here $AssetName
$SumsOut   = Join-Path $Here "SHA256SUMS.txt"

Write-Host ""
Write-Host "  Building Eyve $Version release package..." -ForegroundColor Cyan
Write-Host "  Source : $SourceDir"
Write-Host "  Output : $DistDir"
Write-Host ""

# -- limpiar build anterior ---------------------------------------------------
if (Test-Path $DistDir) {
    Write-Host "  Removing previous build..."
    Remove-Item $DistDir -Recurse -Force
}
New-Item -ItemType Directory -Path $DistDir -Force | Out-Null

# -- copiar el paquete eyve/ (sin __pycache__, .pyc ni logs) ------------------
Write-Host "  Copying eyve package..."
$src = Join-Path $SourceDir "eyve"
$dst = Join-Path $DistDir  "eyve"
$copied = 0
Get-ChildItem $src -Recurse | Where-Object {
    $_.FullName -notmatch '__pycache__' -and $_.Extension -notin '.pyc', '.log'
} | ForEach-Object {
    $rel = $_.FullName.Substring($src.Length).TrimStart('\')
    $target = Join-Path $dst $rel
    if ($_.PSIsContainer) {
        New-Item -ItemType Directory -Force -Path $target | Out-Null
    } else {
        New-Item -ItemType Directory -Force -Path (Split-Path $target) | Out-Null
        Copy-Item $_.FullName -Destination $target -Force
        $copied++
    }
}
Write-Host "    $copied archivos"

# -- archivos raiz de la distribucion -----------------------------------------
Write-Host "  Copying root files..."
foreach ($f in @("requirements.txt", "LICENSE", "THIRD_PARTY_NOTICES.md")) {
    $p = Join-Path $SourceDir $f
    if (Test-Path $p) { Copy-Item $p $DistDir -Force }
}
# instaladores + README del tester (viven en Release/, son la version buena)
foreach ($f in @("setup.bat", "run.bat", "README.md")) {
    Copy-Item (Join-Path $Here $f) (Join-Path $DistDir $f) -Force
}

# -- modelo de la demo textil -------------------------------------------------
# Dentro de eyve/ y no en projects/: el actualizador nunca toca projects/,
# asi que quien actualice no lo recibiria. demo_screen lo busca ahi.
$ModeloSrc = Join-Path $SourceDir "projects\Demo_Textil\models\best.pt"
if (-not (Test-Path $ModeloSrc)) {
    Write-Host "  FALLA: no esta el modelo de la demo en $ModeloSrc" -ForegroundColor Red
    Write-Host "         (python -m eyve.demo.train --out projects/Demo_Textil)" -ForegroundColor Red
    exit 1
}
$ModeloDst = Join-Path $DistDir "eyve\demo\modelo"
New-Item -ItemType Directory -Force -Path $ModeloDst | Out-Null
Copy-Item $ModeloSrc (Join-Path $ModeloDst "best.pt") -Force
Write-Host "  Modelo de la demo: $([math]::Round((Get-Item $ModeloSrc).Length / 1MB, 1)) MB"

# El de la tela realista ("Tela realista" en la demo): el de siempre marca
# cada flor como mancha, asi que sin este YOLO se apaga en esa tela.
$RealSrc = Join-Path $SourceDir "projects\Demo_Textil_Real\models\best.pt"
if (-not (Test-Path $RealSrc)) {
    Write-Host "  FALLA: no esta el modelo de la tela realista en $RealSrc" -ForegroundColor Red
    Write-Host "         (python -m eyve.demo.train --out projects/Demo_Textil_Real --frames 1200 --epochs 60 --realista)" -ForegroundColor Red
    exit 1
}
Copy-Item $RealSrc (Join-Path $ModeloDst "best_real.pt") -Force
Write-Host "  Modelo de la tela realista: $([math]::Round((Get-Item $RealSrc).Length / 1MB, 1)) MB"

# carpeta de proyectos vacia
$projects = Join-Path $DistDir "projects"
New-Item -ItemType Directory -Path $projects -Force | Out-Null
Set-Content -Path (Join-Path $projects ".gitkeep") -Value "" -Encoding ascii

# -- validar los .bat ANTES de empaquetar -------------------------------------
# Historial real: (1) LF en vez de CRLF -> 'La sintaxis del comando no es
# correcta' y la ventana se cierra antes de cualquier pause; (2) un '|' sin
# escapar en el banner ASCII -> cmd lo lee como pipe y aborta. Ninguno de los
# dos se ve en el editor. Se validan aqui y el build FALLA si algo no cuadra.
Write-Host ""
Write-Host "  Validando .bat..."
$batProblems = 0
foreach ($bat in Get-ChildItem $DistDir -Filter *.bat) {
    $bytes = [System.IO.File]::ReadAllBytes($bat.FullName)
    $text  = [System.Text.Encoding]::ASCII.GetString($bytes)
    $lf = 0; $crlf = 0
    for ($i = 0; $i -lt $bytes.Length; $i++) {
        if ($bytes[$i] -eq 0x0A) { $lf++; if ($i -gt 0 -and $bytes[$i-1] -eq 0x0D) { $crlf++ } }
    }
    $nonAscii = ($bytes | Where-Object { $_ -gt 0x7F }).Count
    $issues = @()
    if ($lf -ne $crlf)    { $issues += "finales de linea LF ($($lf-$crlf) sin CR) - cmd se descarrila" }
    if ($nonAscii -gt 0)  { $issues += "$nonAscii bytes no-ASCII - codepage impredecible en la PC del tester" }
    # echo con | < > & sin ^ delante = operador de cmd dentro de un texto
    $n = 0
    foreach ($line in ($text -split "`r`n")) {
        $n++
        if ($line -match '^\s*echo(\s|\.)(.*)$') {
            $payload = $Matches[2]
            if ($payload -match '(?<!\^)[|<>&]') { $issues += "linea ${n}: echo con operador sin escapar -> $($line.Trim())" }
        }
    }
    if ($issues.Count -eq 0) {
        Write-Host "    OK    $($bat.Name)" -ForegroundColor Green
    } else {
        foreach ($m in $issues) { Write-Host "    FALLA $($bat.Name): $m" -ForegroundColor Red }
        $batProblems += $issues.Count
    }
}
if ($batProblems -gt 0) {
    Write-Host ""
    Write-Host "  Build abortado: $batProblems problema(s) en archivos .bat" -ForegroundColor Red
    exit 1
}

# -- ZIP ----------------------------------------------------------------------
Write-Host ""
Write-Host "  Creating $DistName.zip..."
if (Test-Path $ZipOut) { Remove-Item $ZipOut -Force }
Compress-Archive -Path (Join-Path $DistDir '*') -DestinationPath $ZipOut -Force

$sizeMb = [math]::Round((Get-Item $ZipOut).Length / 1MB, 2)
$hash   = (Get-FileHash $ZipOut -Algorithm SHA256).Hash
# SHA256SUMS.txt en formato sha256sum (hash minusculas, dos espacios, nombre):
# se sube como segundo asset del release y `sha256sum -c` lo verifica.
Set-Content -Path $SumsOut -Value ("{0}  {1}" -f $hash.ToLower(), $AssetName) -Encoding ascii -NoNewline
if ((Get-Item $ZipOut).Length -ge 2GB) { Write-Host "  FALLA: el asset supera el limite de 2 GB de GitHub" -ForegroundColor Red; exit 1 }

# -- verificacion del contenido -----------------------------------------------
Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip     = [System.IO.Compression.ZipFile]::OpenRead($ZipOut)
$entries = $zip.Entries | Select-Object -ExpandProperty FullName
$zip.Dispose()

$checks = @(
    @{ Name = "sin __pycache__"; Ok = -not ($entries | Where-Object { $_ -match '__pycache__' }) }
    @{ Name = "sin .pyc";        Ok = -not ($entries | Where-Object { $_ -match '\.pyc$' }) }
    @{ Name = "setup.bat";       Ok = [bool]($entries | Where-Object { $_ -match '^setup\.bat$' }) }
    @{ Name = "run.bat";         Ok = [bool]($entries | Where-Object { $_ -match '^run\.bat$' }) }
    @{ Name = "README.md";       Ok = [bool]($entries | Where-Object { $_ -match '^README\.md$' }) }
    @{ Name = "requirements";    Ok = [bool]($entries | Where-Object { $_ -match 'requirements\.txt$' }) }
    @{ Name = "modulos Pro";     Ok = [bool]($entries | Where-Object { $_ -match 'polarity_module\.py$' }) }
    @{ Name = "tracker";         Ok = [bool]($entries | Where-Object { $_ -match 'tracker\.py$' }) }
    @{ Name = "modelo de la demo"; Ok = [bool]($entries | Where-Object { $_ -match 'demo[\\/]modelo[\\/]best\.pt$' }) }
)
Write-Host ""
Write-Host "  Verificacion del ZIP:"
$failed = 0
foreach ($c in $checks) {
    if ($c.Ok) {
        Write-Host "    OK    $($c.Name)" -ForegroundColor Green
    } else {
        Write-Host "    FALLA $($c.Name)" -ForegroundColor Red
        $failed++
    }
}

Write-Host ""
Write-Host "  ----------------------------------------------------"
if ($failed -eq 0) {
    Write-Host "   Release listo" -ForegroundColor Green
} else {
    Write-Host "   Release con $failed problema(s)" -ForegroundColor Red
}
Write-Host ""
Write-Host "   Asset    : $ZipOut"
Write-Host "   Sums     : $SumsOut"
Write-Host "   Tamano   : $sizeMb MB  ($($entries.Count) archivos)"
Write-Host "   SHA-256  : $hash"
Write-Host ""
Write-Host "   Sube AMBOS archivos al release v$Version de GitHub (RELEASE.md, paso 3)."
Write-Host "  ----------------------------------------------------"
Write-Host ""

exit $failed
