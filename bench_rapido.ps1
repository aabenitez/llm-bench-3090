<#
=============================================================================
 bench_rapido.ps1 - Medicion rapida con llama-bench, comparable con la HP 805 G9

 Repite exactamente la medicion que se hizo en la HP Elite SFF 805 G9
 (llama-bench -fa on -p 512 -n 128 -d 0,4096,16384) pero en la GPU de esta PC,
 y agrega los resultados a benchmarks\benchmarks.json con el nombre del equipo.
 La pagina index.html muestra todos los equipos y los compara.

 A diferencia de bench_windows.ps1 (llama-server + llama-benchy, mas completo),
 este script no levanta servidor: mide el motor directo, igual que en la HP.

 Por defecto mide los modelos de la HP (los mismos repos y cuantizaciones).
 Los toma de modelos.txt, asi que respeta la RAM minima y los flags de cada uno
 (--n-cpu-moe, -ctk/-ctv). Si un modelo no esta descargado, primero lo baja
 mostrando la barra de progreso.

 Ejemplos:
   .\bench_rapido.ps1                              # modelos de la HP en CUDA0
   .\bench_rapido.ps1 -Solo "gpt-oss-20b,lfm2.5-8b-q4"
   .\bench_rapido.ps1 -Solo todos                  # toda la lista de modelos.txt
   .\bench_rapido.ps1 -FlashAttn "on,off"          # mide tambien sin flash attention
   .\bench_rapido.ps1 -Equipo 7800X3D-32GB-6000-RTX3090

 Requisitos: llama-bench.exe (llama.cpp build CUDA) y nvidia-smi.
 Compatible con Windows PowerShell 5.1 y PowerShell 7.
=============================================================================
#>
[CmdletBinding()]
param(
    [string]$Equipo      = "",                  # vacio = CPU-RAM-GPU, ej. 7800X3D-32GB-RTX3090
    [string]$Modelos     = "",                  # vacio = modelos.txt junto al script
    [string]$Solo        = "",                  # vacio = modelos de la HP; "todos" = toda la lista
    [string]$Dispositivo = "CUDA0",             # ver nombres con: llama-bench --list-devices
    [string]$Depth       = "0,4096,16384",
    [int]   $PP          = 512,
    [int]   $TG          = 128,
    [int]   $Reps        = 5,
    [string]$FlashAttn   = "on",                # "on", "off" u "on,off"
    [string]$Bench       = $(if ($env:LLAMA_BENCH) { $env:LLAMA_BENCH } else { "" }),
    [string]$Datos       = "",                  # vacio = carpeta benchmarks junto al script
    [switch]$SinGuardar                         # no modifica benchmarks.json ni equipos.json
)

# En PowerShell 5.1, con [CmdletBinding()] y "powershell -File" (como lo llama
# el .bat), $PSScriptRoot esta vacio dentro de param(). En el cuerpo si anda.
if (-not $Modelos) { $Modelos = Join-Path $PSScriptRoot "modelos.txt" }
if (-not $Datos)   { $Datos   = Join-Path $PSScriptRoot "benchmarks" }

$ErrorActionPreference = "Continue"
$Utf8 = New-Object Text.UTF8Encoding $false

function Log  ($m) { Write-Host ("[{0}] {1}" -f (Get-Date -Format HH:mm:ss), $m) -ForegroundColor Cyan }
function Warn ($m) { Write-Host ("[{0}] AVISO: {1}" -f (Get-Date -Format HH:mm:ss), $m) -ForegroundColor Yellow }
function Err  ($m) { Write-Host ("[{0}] ERROR: {1}" -f (Get-Date -Format HH:mm:ss), $m) -ForegroundColor Red }

# Modelos medidos en la HP (nombres de modelos.txt)
$GrupoHP = @("gpt-oss-20b", "qwen3-coder-30b-q4", "qwen3.6-35b-iq4", "gemma4-26b-q4", "glm-4.7-flash-q4",
             "lfm2.5-8b-q4", "nemotron-nano-9b-q4", "qwen2.5-coder-7b-q4", "nemotron-9b-opencode-q4",
             "nemotron3.5-lightning-q4", "gemma4-e4b-q4")

# Nombre que se muestra en benchmarks.json / index.html. Tiene que coincidir con
# el que se uso en la HP para que la pagina pueda comparar el mismo modelo.
$NombreVisible = @{
    "gpt-oss-20b"              = "gpt-oss-20b"
    "qwen3-coder-30b-q4"       = "Qwen3-Coder-30B-A3B"
    "qwen3.6-35b-iq4"          = "Qwen3.6-35B-A3B"
    "gemma4-26b-q4"            = "Gemma-4-26B-A4B"
    "glm-4.7-flash-q4"         = "GLM-4.7-Flash"
    "lfm2.5-8b-q4"             = "LFM2.5-8B-A1B"
    "nemotron-nano-9b-q4"      = "Nemotron-Nano-9B-v2"
    "qwen2.5-coder-7b-q4"      = "Qwen2.5-Coder-7B"
    "nemotron-9b-opencode-q4"  = "Nemotron-9B-OpenCode"
    "nemotron3.5-lightning-q4" = "Nemotron-3.5-Lightning-30B-A3B"
    "gemma4-e4b-q4"            = "Gemma-4-E4B"
}

# --- JSON: una fila por linea en benchmarks.json, sangria simple en equipos.json
function JStr ([string]$s) {
    $b = New-Object Text.StringBuilder
    [void]$b.Append('"')
    foreach ($ch in $s.ToCharArray()) {
        switch ($ch) {
            '"'  { [void]$b.Append('\"') }
            '\'  { [void]$b.Append('\\') }
            "`n" { [void]$b.Append('\n') }
            "`r" { [void]$b.Append('\r') }
            "`t" { [void]$b.Append('\t') }
            default { if ([int]$ch -lt 32) { [void]$b.AppendFormat('\u{0:x4}', [int]$ch) } else { [void]$b.Append($ch) } }
        }
    }
    [void]$b.Append('"')
    $b.ToString()
}
function JVal ($v) {
    if ($null -eq $v) { return 'null' }
    if ($v -is [bool]) { return $(if ($v) { 'true' } else { 'false' }) }
    if ($v -is [int] -or $v -is [long] -or $v -is [double] -or $v -is [decimal] -or $v -is [single]) {
        return ([double]$v).ToString("R", [Globalization.CultureInfo]::InvariantCulture)
    }
    if ($v -is [array]) { return '[' + (($v | ForEach-Object { JVal $_ }) -join ', ') + ']' }
    return JStr "$v"
}
function JObj ($o) {
    $props = if ($o -is [Collections.IDictionary]) { $o.Keys | ForEach-Object { ,@($_, $o[$_]) } }
             else { $o.PSObject.Properties | ForEach-Object { ,@($_.Name, $_.Value) } }
    '{' + (($props | ForEach-Object { (JStr $_[0]) + ':' + (JVal $_[1]) }) -join ',') + '}'
}
function LeerJsonArray ($ruta) {
    if (-not (Test-Path $ruta)) { return @() }
    $txt = [IO.File]::ReadAllText($ruta, $Utf8)
    if (-not $txt.Trim()) { return @() }
    # ForEach-Object desarma el array (en PS 5.1 ConvertFrom-Json lo devuelve envuelto)
    return @($txt | ConvertFrom-Json | ForEach-Object { $_ })
}
function GuardarFilas ($filas, $ruta) {
    $txt = "[`n" + (($filas | ForEach-Object { " " + (JObj $_) }) -join ",`n") + "`n]`n"
    [IO.File]::WriteAllText($ruta, $txt, $Utf8)
}
function GuardarEquipos ($lista, $ruta) {
    $bloques = foreach ($e in $lista) {
        $campos = foreach ($p in $e.PSObject.Properties) {
            if ($p.Value -is [array]) {
                $items = @($p.Value | ForEach-Object { "   " + (JStr "$_") })
                if ($items.Count) { "  " + (JStr $p.Name) + ": [`n" + ($items -join ",`n") + "`n  ]" }
                else { "  " + (JStr $p.Name) + ": []" }
            } else { "  " + (JStr $p.Name) + ": " + (JVal $p.Value) }
        }
        " {`n" + ($campos -join ",`n") + "`n }"
    }
    [IO.File]::WriteAllText($ruta, "[`n" + ($bloques -join ",`n") + "`n]`n", $Utf8)
}

# --- Ubicar llama-bench.exe: -Bench / LLAMA_BENCH, LLAMA_DIR, carpeta llama.cpp
#     junto al script, el PATH, o la carpeta de llama-server.exe
function BuscarBench {
    $cands = @()
    if ($Bench) { $cands += $Bench }
    if ($env:LLAMA_DIR) { $cands += (Join-Path $env:LLAMA_DIR "llama-bench.exe"), (Join-Path $env:LLAMA_DIR "build\bin\Release\llama-bench.exe") }
    $cands += (Join-Path $PSScriptRoot "llama.cpp\llama-bench.exe"), (Join-Path $PSScriptRoot "llama.cpp\build\bin\Release\llama-bench.exe")
    foreach ($c in $cands) { if (Test-Path $c) { return (Resolve-Path $c).Path } }
    foreach ($n in @("llama-bench.exe", "llama-bench")) {
        $g = Get-Command $n -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($g) { return $g.Source }
    }
    $srv = if ($env:LLAMA_SERVER) { $env:LLAMA_SERVER } else { "llama-server.exe" }
    $g = Get-Command $srv -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($g) { $c = Join-Path (Split-Path $g.Source) "llama-bench.exe"; if (Test-Path $c) { return $c } }
    return $null
}

# --- Cache de Hugging Face (la misma que usa llama.cpp con -hf)
$Cache = if ($env:HF_HUB_CACHE) { $env:HF_HUB_CACHE } elseif ($env:HF_HOME) { Join-Path $env:HF_HOME "hub" } `
         else { Join-Path $env:USERPROFILE ".cache\huggingface\hub" }
function YaDescargado ($repoCuant) {
    $repo, $cuant = $repoCuant -split ':', 2
    # Sin ":CUANT" (ej. ggml-org/gpt-oss-20b-GGUF) llama.cpp elige el archivo
    # del repo; alcanza con que haya algun .gguf completo.
    if (-not $cuant) { $cuant = "" }
    $dir = Join-Path $Cache ("models--" + ($repo -replace '/', '--'))
    if (-not (Test-Path (Join-Path $dir "snapshots"))) { return $false }
    if (Get-ChildItem $dir -Recurse -Filter "*.incomplete" -ErrorAction SilentlyContinue | Select-Object -First 1) { return $false }
    $g = Get-ChildItem (Join-Path $dir "snapshots") -Recurse -Filter "*.gguf" -ErrorAction SilentlyContinue |
         Where-Object { $_.Name -like "*$cuant*" -and $_.Name -notmatch 'mmproj' } | Select-Object -First 1
    return [bool]$g
}

# --- Traduce los flags de llama-server de modelos.txt a los de llama-bench
function ArgsBench ([string]$extra) {
    $t = @($extra -split '\s+' | Where-Object { $_ -and $_ -ne "-" })
    $out = @(); $i = 0
    while ($i -lt $t.Count) {
        $a = $t[$i]
        switch -regex ($a) {
            '^(--n-cpu-moe|-ncmoe)$'          { $out += "-ncmoe", $t[$i + 1]; $i += 2; continue }
            '^(-ctk|--cache-type-k)$'         { $out += "-ctk", $t[$i + 1]; $i += 2; continue }
            '^(-ctv|--cache-type-v)$'         { $out += "-ctv", $t[$i + 1]; $i += 2; continue }
            '^(-ot|--override-tensor)$'       { $out += "-ot", $t[$i + 1]; $i += 2; continue }
            '^(--no-mmproj|--jinja)$'         { $i += 1; continue }
            default { Warn "Flag '$a' no aplica a llama-bench; se ignora."; $i += 1 }
        }
    }
    return ,$out
}

function Cuantizacion ($archivo, $repoCuant) {
    $base = [IO.Path]::GetFileNameWithoutExtension("$archivo") -replace '-\d{5}-of-\d{5}$', ''
    $ms = [regex]::Matches($base, '(?i)(UD-)?(IQ\d_[A-Z0-9]+(_[A-Z0-9]+)*|Q\d_[A-Z0-9]+(_[A-Z0-9]+)*|MXFP4(_MOE)?|BF16|F16|F32)')
    if ($ms.Count) { return $ms[$ms.Count - 1].Value.ToUpper() }
    $q = ($repoCuant -split ':', 2)[1]
    return $(if ($q) { $q } else { "?" })
}

function FlashTxt ($v) {
    if ($v -is [bool]) { return $(if ($v) { "on" } else { "off" }) }
    $s = "$v".ToLower()
    if ($s -in @("1", "true", "on", "enabled")) { return "on" }
    if ($s -in @("0", "false", "off", "disabled")) { return "off" }
    return $s
}

# Muestra lo nuevo de un archivo de log mientras otro proceso lo escribe
function MostrarNuevo ($ruta, [ref]$pos) {
    if (-not (Test-Path $ruta)) { return }
    $fs = [IO.File]::Open($ruta, 'Open', 'Read', 'ReadWrite')
    try {
        if ($fs.Length -le $pos.Value) { return }
        [void]$fs.Seek($pos.Value, 'Begin')
        $buf = New-Object byte[] ($fs.Length - $pos.Value)
        $n = $fs.Read($buf, 0, $buf.Length)
        $pos.Value += $n
        $txt = $Utf8.GetString($buf, 0, $n) -replace "`r", ""
        foreach ($l in ($txt -split "`n")) {
            if ($l -match 'llama-bench: benchmark|error|failed|CUDA|ggml_cuda_init|Device \d') { Write-Host "    $l" -ForegroundColor DarkGray }
        }
    } finally { $fs.Close() }
}

# ----------------------------- Verificaciones --------------------------------
$benchExe = BuscarBench
if (-not $benchExe) {
    Err "No se encontro llama-bench.exe."
    Write-Host "  Descargar llama.cpp (build win-cuda) de https://github.com/ggml-org/llama.cpp/releases"
    Write-Host "  y agregar la carpeta al PATH, o indicar la ruta con -Bench C:\llama.cpp\llama-bench.exe"
    exit 1
}
if (-not (Test-Path $Modelos)) { Err "No existe $Modelos"; exit 1 }
$fas = @($FlashAttn -split ',' | ForEach-Object { $_.Trim().ToLower() } | Where-Object { $_ })
foreach ($f in $fas) { if ($f -notin @("on", "off")) { Err "-FlashAttn acepta on, off u on,off (recibido: $FlashAttn)"; exit 1 } }
$depths = @($Depth -split '[,\s]+' | Where-Object { $_ } | ForEach-Object { [int]$_ })

# ----------------------------- Info del sistema ------------------------------
$cpuInfo = Get-CimInstance Win32_Processor | Select-Object -First 1
$cs      = Get-CimInstance Win32_ComputerSystem
$osInfo  = Get-CimInstance Win32_OperatingSystem
$modulos = @(Get-CimInstance Win32_PhysicalMemory)
$ramVel  = ($modulos | Select-Object -First 1).ConfiguredClockSpeed
$ramGB   = [math]::Round($cs.TotalPhysicalMemory / 1GB, 1)      # utilizable (para la RAM minima)
$ramInst = [math]::Round((($modulos | Measure-Object Capacity -Sum).Sum) / 1GB)   # instalada (etiqueta)
if (-not $ramInst) { $ramInst = [math]::Round($ramGB) }
$gpuNombre = "GPU"; $gpuVram = 0; $gpuDriver = "?"
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    $idx = if ($Dispositivo -match '^CUDA(\d+)$') { $Matches[1] } else { "0" }
    $gl = (& nvidia-smi -i $idx --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits) -split ',\s*'
    if ($gl.Count -ge 3) { $gpuNombre = $gl[0].Trim(); $gpuVram = [math]::Round([double]$gl[1] / 1024); $gpuDriver = $gl[2].Trim() }
}
if (-not $Equipo) {
    $cpuCorto = [regex]::Match($cpuInfo.Name, '\d{4}X3D|\d{4}X?').Value
    $gpuCorto = ([regex]::Match($gpuNombre, '(RTX|GTX|RX)\s*\d{3,4}(\s*Ti|\s*XT)?').Value) -replace '\s', ''
    if (-not $gpuCorto) { $gpuCorto = $Dispositivo }
    $Equipo = "{0}-{1}GB-{2}" -f $cpuCorto, $ramInst, $gpuCorto
}
$Equipo = $Equipo -replace '\s', '_'

$sello = Get-Date -Format yyyyMMdd_HHmmss
$Salida = Join-Path $PSScriptRoot ("resultados\rapido\{0}_{1}" -f $sello, $Equipo)
New-Item -ItemType Directory -Force $Salida | Out-Null

Log "Equipo:      $Equipo"
Log ("Sistema:     {0}, {1} GB RAM @ {2} MT/s" -f $cpuInfo.Name.Trim(), $ramGB, $ramVel)
Log "GPU:         $gpuNombre ($gpuVram GB, driver $gpuDriver) -> -dev $Dispositivo"
Log "llama-bench: $benchExe"
Log "Parametros:  -fa $($fas -join ',') -p $PP -n $TG -d $($depths -join ',') -r $Reps"
Log "Salida:      $Salida"

# ----------------------------- Lista de modelos ------------------------------
$lista = @()
foreach ($linea in [IO.File]::ReadAllLines($Modelos, $Utf8)) {
    $t = $linea.Trim()
    if (-not $t -or $t.StartsWith('#')) { continue }
    $c = @($linea -split '\|' | ForEach-Object { $_.Trim() })
    $lista += [pscustomobject]@{
        nombre = $c[0]; repo = $c[1]; ramMin = [double]$c[4]
        extra = $(if ($c.Count -gt 5) { $c[5] } else { "" })
        gpusMin = $(if ($c.Count -gt 6 -and $c[6]) { [int]$c[6] } else { 1 })
    }
}
$pedidos = if ($Solo -eq "todos") { @($lista.nombre) }
           elseif ($Solo) { @($Solo -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ }) }
           else { $GrupoHP }
foreach ($p in $pedidos) { if ($lista.nombre -notcontains $p) { Warn "'$p' no esta en $Modelos; se ignora." } }
$lista = @($lista | Where-Object { $pedidos -contains $_.nombre })
if (-not $lista.Count) { Err "No hay modelos para medir."; exit 1 }

# ----------------------------- Bucle de modelos ------------------------------
$benchJson = Join-Path $Datos "benchmarks.json"
$filas = @(LeerJsonArray $benchJson)
$nuevas = @(); $ok = 0; $fallos = 0; $saltados = 0; $build = ""

foreach ($m in $lista) {
    Write-Host ""
    Log "===================== $($m.nombre) ====================="
    if ($m.gpusMin -gt 1) { Warn "Requiere $($m.gpusMin) GPUs; llama-bench usa un solo dispositivo. Se salta."; $saltados++; continue }
    if ($ramGB -lt $m.ramMin * 0.9) { Warn "Requiere $($m.ramMin) GB de RAM y hay $ramGB GB. Se salta."; $saltados++; continue }

    # 1) Descarga (con barra de progreso) si hace falta
    if (-not (YaDescargado $m.repo)) {
        Log "No esta en la cache: descargando $($m.repo) ..."
        & $benchExe -hf $m.repo -ngl 0 -p 16 -n 0 -r 1 --no-warmup | Out-Null
        if ($LASTEXITCODE -ne 0) { Err "Fallo la descarga de $($m.repo)."; $fallos++; continue }
    }

    # 2) Medicion
    $extra = ArgsBench $m.extra
    $argsB = @("-hf", $m.repo, "-dev", $Dispositivo, "-ngl", "99", "-fa", ($fas -join ','),
               "-p", "$PP", "-n", "$TG", "-d", ($depths -join ','), "-r", "$Reps", "--progress", "-o", "json") + $extra
    $crudo = Join-Path $Salida "$($m.nombre).json"
    $log   = Join-Path $Salida "$($m.nombre).log"
    Log "llama-bench $($argsB -join ' ')"
    $reloj = [Diagnostics.Stopwatch]::StartNew()
    $p = Start-Process -FilePath $benchExe -ArgumentList $argsB -NoNewWindow -PassThru `
                       -RedirectStandardOutput $crudo -RedirectStandardError $log
    $null = $p.Handle   # necesario para leer ExitCode despues
    $pos = [long]0
    while (-not $p.HasExited) { MostrarNuevo $log ([ref]$pos); Start-Sleep -Seconds 2 }
    $p.WaitForExit(); MostrarNuevo $log ([ref]$pos)
    Log ("Terminado en {0:N0} s (codigo {1})" -f $reloj.Elapsed.TotalSeconds, $p.ExitCode)

    $res = @()
    try { $res = @(LeerJsonArray $crudo) } catch { $res = @() }
    if ($p.ExitCode -ne 0 -or -not $res.Count) {
        Err "Fallo la medicion de $($m.nombre). Ultimas lineas de $log :"
        Get-Content $log -Tail 12 -ErrorAction SilentlyContinue | ForEach-Object { Write-Host "    $_" }
        $fallos++; continue
    }

    # 3) Una fila por (flash attention, profundidad) con pp y tg juntos, como en la HP
    $r0 = $res[0]
    $visible = if ($NombreVisible.ContainsKey($m.nombre)) { $NombreVisible[$m.nombre] } else { $m.nombre }
    $cuant = Cuantizacion $r0.model_filename $m.repo
    $build = "{0} ({1})" -f $r0.build_commit, $r0.build_number
    foreach ($fa in $fas) {
        foreach ($d in $depths) {
            $sel = @($res | Where-Object { (FlashTxt $_.flash_attn) -eq $fa -and [int]$_.n_depth -eq $d })
            $ppR = $sel | Where-Object { [int]$_.n_prompt -gt 0 -and [int]$_.n_gen -eq 0 } | Select-Object -First 1
            $tgR = $sel | Where-Object { [int]$_.n_gen -gt 0 -and [int]$_.n_prompt -eq 0 } | Select-Object -First 1
            if (-not $ppR -and -not $tgR) { Warn "Sin datos para fa=$fa depth=$d"; continue }
            $previas = @($filas + $nuevas | Where-Object { $_.equipo -eq $Equipo -and $_.model -eq $visible -and
                                                          "$($_.flash_attn)" -eq $fa -and [int]$_.depth -eq $d })
            $run = $previas.Count + 1
            $fecha = if ("$($r0.test_time)" -match '^\d{4}-\d{2}-\d{2}') { $Matches[0] } else { Get-Date -Format yyyy-MM-dd }
            $nuevas += [pscustomobject][ordered]@{
                id         = "${Equipo}:$($m.nombre)-$fa-$d-$run"
                equipo     = $Equipo
                model      = $visible
                quant      = $cuant
                size_gib   = [math]::Round([double]$r0.model_size / 1GB, 2)
                params_b   = [math]::Round([double]$r0.model_n_params / 1e9, 2)
                flash_attn = $fa
                depth      = $d
                run        = $run
                pp_tps     = $(if ($ppR) { [math]::Round([double]$ppR.avg_ts, 2) } else { $null })
                pp_sd      = $(if ($ppR) { [math]::Round([double]$ppR.stddev_ts, 2) } else { $null })
                tg_tps     = $(if ($tgR) { [math]::Round([double]$tgR.avg_ts, 2) } else { $null })
                tg_sd      = $(if ($tgR) { [math]::Round([double]$tgR.stddev_ts, 2) } else { $null })
                date       = $fecha
                build      = $build
                args       = ($extra -join ' ')
            }
        }
    }
    $ultimas = @($nuevas | Where-Object { $_.model -eq $visible -and $_.flash_attn -eq $fas[0] })
    Log ("OK {0} [{1}, {2} GiB]  tg: {3} tok/s  pp: {4} tok/s  (contexto {5})" -f $visible, $cuant, $ultimas[0].size_gib,
         (($ultimas | ForEach-Object { $_.tg_tps }) -join ' / '), (($ultimas | ForEach-Object { $_.pp_tps }) -join ' / '),
         (($ultimas | ForEach-Object { if ($_.depth) { "$($_.depth / 1024)k" } else { "0" } }) -join ' / '))
    $ok++

    # Guarda despues de cada modelo: si se corta a mitad, no se pierde lo medido
    if (-not $SinGuardar) { GuardarFilas ($filas + $nuevas) $benchJson }
}

# ----------------------------- Ficha del equipo ------------------------------
if (-not $SinGuardar -and $nuevas.Count) {
    $rutaEq = Join-Path $Datos "equipos.json"
    $equipos = @(LeerJsonArray $rutaEq)
    $previo = $equipos | Where-Object { $_.id -eq $Equipo } | Select-Object -First 1
    $cpuCorto = $cpuInfo.Name.Trim() -replace '\s+\d+-Core Processor$', ''
    $nombre = "$cpuCorto + $($gpuNombre -replace '^NVIDIA (GeForce )?', '')"
    if ($previo -and $previo.nombre) { $nombre = $previo.nombre }
    $corto = ("{0} {1}" -f [regex]::Match($cpuInfo.Name, '\d{4}X3D|\d{4}X?').Value,
              ([regex]::Match($gpuNombre, '\d{3,4}(\s*Ti|\s*XT)?').Value -replace '\s', '')).Trim()
    if (-not $corto) { $corto = $Equipo }
    if ($previo -and $previo.corto) { $corto = $previo.corto }
    # Se conservan las notas escritas a mano. Ojo: @() afuera para que una sola
    # nota siga siendo una lista (un $() la convertiria en texto).
    $notas = @("Modelo completo en la VRAM, salvo los que tienen -ncmoe en el campo args de benchmarks.json: esos dejan parte de los expertos MoE en la CPU y la RAM.")
    if ($previo -and $previo.notas) { $notas = @($previo.notas) }
    $ficha = [pscustomobject][ordered]@{
        id      = $Equipo
        nombre  = $nombre
        corto   = $corto
        chips   = @(
            $cpuCorto
            "$gpuNombre $gpuVram GB"
            "driver NVIDIA $gpuDriver"
            "$ramInst GB RAM @ $ramVel MT/s"
            "$($osInfo.Caption -replace '^Microsoft ', '')"
            "llama.cpp $build - llama-bench"
        )
        comando = "llama-bench -hf <repo:cuant> -dev $Dispositivo -ngl 99 -fa $($fas -join ',') -p $PP -n $TG -d $($depths -join ',') -r $Reps"
        notas   = $notas
        repo    = "https://github.com/aabenitez/llm-bench-3090"
    }
    $equipos = @($equipos | Where-Object { $_.id -ne $Equipo }) + $ficha
    GuardarEquipos $equipos $rutaEq
}

Write-Host ""
Log "Terminado: $ok ok, $fallos con error, $saltados saltados."
Log "Resultados crudos en: $Salida"
if (-not $SinGuardar) { Log "Agregados a: $benchJson  (abrir index.html con un servidor local, ver LEEME.md)" }
