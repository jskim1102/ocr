#!/usr/bin/env bash
# OCR 설치 (리눅스·맥). 윈도우에서는 setup.cmd를 더블클릭한다.
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [[ $(hostname -s) == deepi-a6000 ]]; then
  exec python3 -IB "$HOME/harness/engine/host.py" build-up
fi

step() { printf '\n▶ %s\n' "$1"; }
ok()   { printf '  ✓ %s\n' "$1"; }
die()  { printf '\n✗ %s\n' "$1" >&2; exit 1; }

step "Docker 확인"
command -v docker >/dev/null || die "Docker를 설치한 뒤 다시 실행하세요."
if ! info=$(docker info 2>&1); then
  case "$info" in *"permission denied"*) die "이 사용자에게 Docker 실행 권한이 필요합니다." ;; esac
  die "Docker Desktop 또는 Docker 서비스를 켠 뒤 다시 실행하세요."
fi
docker compose version >/dev/null || die "Docker Compose를 설치한 뒤 다시 실행하세요."

env_get() { sed -n "s/^$1=//p" .env | tr -d '\r' | tail -n 1; }
env_set() {
  if ! grep -q "^$1=" .env; then
    printf '%s=%s\n' "$1" "$2" >> .env
  elif [ "$(env_get "$1")" != "$2" ]; then
    rewrite_env "$1" "$2"
  fi
}
env_del() { if grep -q "^$1=" .env; then rewrite_env "$1"; fi; }
rewrite_env() {
  # 임시 파일에 다 쓴 뒤 교체해서 중간에 실패해도 기존 설정을 보존한다.
  local tmp
  tmp=$(mktemp .env.XXXXXX)
  if K="$1" V="${2-}" awk -v keep="$#" '
    index($0, ENVIRON["K"] "=") == 1 { if (keep == 2) print ENVIRON["K"] "=" ENVIRON["V"]; next }
    { print }
  ' .env > "$tmp" && mv -f "$tmp" .env; then return; fi
  rm -f "$tmp"
  die ".env를 저장하지 못했습니다."
}
port_busy() {
  if (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; then return 0; fi
  if command -v ss >/dev/null; then
    ss -Htuln | awk '{print $5}' | grep -E "[:.]$1\$" >/dev/null && return 0
  elif command -v lsof >/dev/null; then
    lsof -nP -iTCP:"$1" -sTCP:LISTEN -iUDP:"$1" 2>/dev/null | grep -E "[:.]$1( |\$)" >/dev/null && return 0
  fi
  return 1
}

step "설정 파일 (.env)"
[ -f .env.example ] || die ".env.example을 찾을 수 없습니다."
if [ ! -f .env ]; then (umask 077; cp .env.example .env); ok ".env.example → .env 복사"; fi
if [ -n "$(tail -c 1 .env)" ]; then echo >> .env; fi
while IFS= read -r line || [ -n "$line" ]; do
  if [[ $line =~ ^([A-Za-z_][A-Za-z0-9_]*)= ]]; then
    key=${BASH_REMATCH[1]}
    if ! grep -q "^$key=" .env; then printf '%s\n' "$line" >> .env; ok "새 항목 $key"; fi
  fi
done < .env.example

ports=$(sed -n 's/^\([A-Za-z0-9_]*_PORT\)=.*/\1/p' .env)
used=" "
for key in $ports; do used="$used$(env_get "$key") "; done
next=18000
for key in $ports; do
  [ -z "$(env_get "$key")" ] || continue
  while [[ $used == *" $next "* ]] || port_busy "$next"; do
    next=$((next + 1))
    [ "$next" -lt 20000 ] || die "빈 포트를 찾을 수 없습니다."
  done
  env_set "$key" "$next"
  ok "$key=$next"
  used="$used$next "
done
cache=$(env_get PADDLE_PDX_CACHE_HOME)
if [ -z "$cache" ]; then cache="$PWD/models"; env_set PADDLE_PDX_CACHE_HOME "$cache"; fi
mkdir -p -- "$cache" || die "모델 폴더를 만들 수 없습니다. $cache"
chmod 600 .env

step "추론 장치 확인"
if docker run --rm --network none --gpus all python:3.12-slim-bookworm \
    python -c "import ctypes as c, sys; cuda=c.CDLL('libcuda.so.1'); n=c.c_int(); sys.exit(not (cuda.cuInit(0)==0 and cuda.cuDeviceGetCount(c.byref(n))==0 and n.value>0))" >/dev/null 2>&1; then
  env_set COMPOSE_PATH_SEPARATOR ":"
  env_set COMPOSE_FILE "docker-compose.yml:docker-compose.gpu.yml"
  ok "NVIDIA GPU용 이미지를 만듭니다."
else
  env_del COMPOSE_FILE
  env_del COMPOSE_PATH_SEPARATOR
  ok "CPU용 이미지를 만듭니다."
fi

# 호출한 셸에 이전 값이 남아 있어도 Compose가 이번 .env를 읽게 한다.
unset COMPOSE_FILE COMPOSE_PATH_SEPARATOR PADDLE_PDX_CACHE_HOME FRONTEND_PORT BACKEND_PORT
step "설정 검사"
docker compose config -q || die ".env 설정을 확인한 뒤 다시 실행하세요."

step "이미지 만들기"
docker compose build || die "OCR 이미지를 만들지 못했습니다."

step "서비스 시작"
ok "서비스 시작 때 GPU를 쓰지 않고 모델 파일을 준비합니다(빈 캐시는 약 1.9GB 다운로드). 첫 OCR 요청에서 모델을 메모리에 올립니다."
if ! docker compose up -d --no-build --pull never --wait --wait-timeout 1800; then
  docker compose ps
  die "서비스 시작에 실패했습니다. docker compose logs backend로 확인하세요."
fi

port=$(env_get FRONTEND_PORT)
printf '접속 : http://localhost:%s\n' "$port"
ips=""
if command -v ip >/dev/null; then
  ips=$(ip -4 -o addr show scope global 2>/dev/null | awk '$2 !~ /^(docker|br-|veth|virbr|bridge|tailscale|tun|wg)/ {split($4,a,"/"); print a[1]}') || ips=""
elif command -v ifconfig >/dev/null; then
  ips=$(ifconfig 2>/dev/null | awk '/^[^[:space:]]/{iface=$1} $1=="inet" && $2 !~ /^(127\.|169\.254\.)/ && iface !~ /^(docker|br-|veth|virbr|bridge|utun|tun|wg)/ {print $2}') || ips=""
fi
for addr in $ips; do printf '접속 : http://%s:%s\n' "$addr" "$port"; done
