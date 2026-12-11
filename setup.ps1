# OCR 설치 (윈도우). setup.cmd를 더블클릭한다.
$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot
Set-Location -LiteralPath $Root

function Step($message) { Write-Host ''; Write-Host "> $message" -ForegroundColor Cyan }
function Ok($message)   { Write-Host "  OK $message" }
function Die($message)  { Write-Host "X $message" -ForegroundColor Red; exit 1 }

Step 'Docker 확인'
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) { Die 'Docker Desktop을 설치한 뒤 다시 실행하세요.' }
& docker info > $null
if ($LASTEXITCODE -ne 0) { Die 'Docker Desktop을 켠 뒤 다시 실행하세요.' }
& docker compose version > $null
if ($LASTEXITCODE -ne 0) { Die 'Docker Compose를 설치한 뒤 다시 실행하세요.' }

$EnvPath = Join-Path $Root '.env'
$ExPath = Join-Path $Root '.env.example'
function EnvGet($key) {
  $value = $null
  foreach ($line in $Lines) { if ($line.StartsWith("$key=")) { $value = $line.Substring($key.Length + 1) } }
  return $value
}
function EnvSet($key, $value) {
  $found = $false
  for ($i = 0; $i -lt $Lines.Count; $i++) {
    if ($Lines[$i].StartsWith("$key=")) {
      $found = $true
      if ($Lines[$i] -cne "$key=$value") { $Lines[$i] = "$key=$value"; $script:dirty = $true }
    }
  }
  if (-not $found) { $Lines.Add("$key=$value"); $script:dirty = $true }
}
function EnvDel($key) {
  for ($i = $Lines.Count - 1; $i -ge 0; $i--) {
    if ($Lines[$i].StartsWith("$key=")) { $Lines.RemoveAt($i); $script:dirty = $true }
  }
}
function PortBusy([int]$port) {
  foreach ($range in $Excluded) { if ($port -ge $range[0] -and $port -le $range[1]) { return $true } }
  if (Get-NetTCPConnection -LocalPort $port -ErrorAction SilentlyContinue) { return $true }
  if (Get-NetUDPEndpoint -LocalPort $port -ErrorAction SilentlyContinue) { return $true }
  return $false
}

Step '설정 파일 (.env)'
if (-not (Test-Path -LiteralPath $ExPath)) { Die '.env.example을 찾을 수 없습니다.' }
if (-not (Test-Path -LiteralPath $EnvPath)) {
  Copy-Item -LiteralPath $ExPath -Destination $EnvPath
  Ok '.env.example -> .env 복사'
}
$dirty = $false
$Lines = [Collections.Generic.List[string]]::new([IO.File]::ReadAllLines($EnvPath))
foreach ($line in [IO.File]::ReadAllLines($ExPath)) {
  if ($line -match '^([A-Za-z_][A-Za-z0-9_]*)=') {
    $key = $Matches[1]
    if ($null -eq (EnvGet $key)) { $Lines.Add($line); $dirty = $true; Ok "새 항목 $key" }
  }
}

# Hyper-V와 WSL이 예약한 포트도 피한다.
$Excluded = @()
foreach ($line in (& netsh interface ipv4 show excludedportrange protocol=tcp)) {
  if ($line -match '^\s*(\d+)\s+(\d+)') { $Excluded += ,@([int]$Matches[1], [int]$Matches[2]) }
}
$ports = @($Lines | Where-Object { $_ -match '^[A-Za-z0-9_]*_PORT=' } | ForEach-Object { $_.Split('=')[0] })
$used = @{}
foreach ($key in $ports) { $used[(EnvGet $key)] = $true }
$next = 18000
foreach ($key in $ports) {
  if (EnvGet $key) { continue }
  while ($used.ContainsKey("$next") -or (PortBusy $next)) {
    $next++
    if ($next -ge 20000) { Die '빈 포트를 찾을 수 없습니다.' }
  }
  EnvSet $key "$next"
  Ok "$key=$next"
  $used["$next"] = $true
}
$cache = EnvGet 'PADDLE_PDX_CACHE_HOME'
if (-not $cache) {
  $cache = (Join-Path $Root 'models').Replace('\', '/')
  EnvSet 'PADDLE_PDX_CACHE_HOME' $cache
}
[void][IO.Directory]::CreateDirectory($cache)

Step '추론 장치 확인'
$probe = "import ctypes as c, sys; cuda=c.CDLL('libcuda.so.1'); n=c.c_int(); sys.exit(not (cuda.cuInit(0)==0 and cuda.cuDeviceGetCount(c.byref(n))==0 and n.value>0))"
# Windows PowerShell 5.1에서는 장치가 없을 때의 네이티브 stderr도 오류 레코드가 된다.
$ErrorActionPreference = 'Continue'
$null = & docker run --rm --network none --gpus all python:3.12-slim-bookworm python -c $probe 2>&1
$ErrorActionPreference = 'Stop'
if ($LASTEXITCODE -eq 0) {
  EnvSet 'COMPOSE_PATH_SEPARATOR' ':'
  EnvSet 'COMPOSE_FILE' 'docker-compose.yml:docker-compose.gpu.yml'
  Ok 'NVIDIA GPU용 이미지를 만듭니다.'
} else {
  EnvDel 'COMPOSE_FILE'
  EnvDel 'COMPOSE_PATH_SEPARATOR'
  Ok 'CPU용 이미지를 만듭니다.'
}

if ($dirty) {
  $tmp = Join-Path $Root ([IO.Path]::GetRandomFileName())
  try {
    [IO.File]::WriteAllLines($tmp, $Lines.ToArray(), [Text.UTF8Encoding]::new($false))
    Move-Item -LiteralPath $tmp -Destination $EnvPath -Force
  } finally {
    if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp }
  }
}

# setup.cmd가 시작한 프로세스에서 이번 .env의 값으로 Compose를 실행한다.
foreach ($key in 'COMPOSE_FILE', 'COMPOSE_PATH_SEPARATOR', 'PADDLE_PDX_CACHE_HOME', 'FRONTEND_PORT', 'BACKEND_PORT') {
  Remove-Item -LiteralPath "Env:$key" -ErrorAction SilentlyContinue
}
Step '설정 검사'
& docker compose config -q
if ($LASTEXITCODE -ne 0) { Die '.env 설정을 확인한 뒤 다시 실행하세요.' }

Step '이미지 만들기'
& docker compose build
if ($LASTEXITCODE -ne 0) { Die 'OCR 이미지를 만들지 못했습니다.' }

Step '서비스 시작'
Ok '서비스 시작 때 GPU를 쓰지 않고 모델 파일을 준비합니다(빈 캐시는 약 1.9GB 다운로드). 첫 OCR 요청에서 모델을 메모리에 올립니다.'
& docker compose up -d --no-build --pull never --wait --wait-timeout 1800
if ($LASTEXITCODE -ne 0) {
  & docker compose ps
  Die '서비스 시작에 실패했습니다. docker compose logs backend로 확인하세요.'
}

$port = EnvGet 'FRONTEND_PORT'
Write-Host "접속 : http://localhost:$port"
Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue | Where-Object {
  $_.IPAddress -notlike '127.*' -and $_.IPAddress -notlike '169.254.*' -and $_.InterfaceAlias -notlike 'vEthernet*'
} | ForEach-Object { Write-Host "접속 : http://$($_.IPAddress):$port" }
