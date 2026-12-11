# ocr

![실행 화면](docs/screenshot.png)

# 설치 · 실행 (setup 스크립트)

```bash
git clone https://github.com/jskim1102/ocr.git
cd ocr
```

| 운영체제 | 실행 |
|---|---|
| 리눅스 · 맥 | `./setup.sh` |
| 윈도우 | `setup.cmd` 더블클릭 (Docker Desktop 필요) |

접속 : `http://<서버 IP>:<FRONTEND_PORT>`

---

* Ctrl+V · ⌘V로 이미지를 붙여 넣으면 모델이 나눈 덩어리마다 글자를 추출하고, 테두리를 누르면 그 덩어리의 글만 복사.
* `PaddleOCR-VL-1.6`을 이 PC에서 실행하므로 외부 OCR API 호출 없음.
* 한 이미지 안의 한국어와 영어를 함께 인식.
* setup이 Docker에서 NVIDIA GPU를 사용할 수 있으면 GPU 구성, 아니면 CPU 구성 선택.
* `docker compose`로 **backend + frontend 두 컨테이너** 동시 실행.

# 환경변수 (`.env`)

* setup이 `.env.example`을 복사해 `.env`를 생성하고, 기존 파일에는 빠진 항목만 추가.
* 빈 포트와 모델 폴더 경로를 자동으로 채우고 GPU 사용 가능 여부에 맞춰 Compose 구성 선택.
* 다시 실행하면 기존 포트와 모델 경로는 유지하고 GPU 사용 가능 여부는 다시 확인.
* 값을 바꿀 때만 `.env`를 직접 수정한 뒤 setup 다시 실행.

| 변수 | 값 | 설명 |
|---|---|---|
| `FRONTEND_PORT` | 자동 | 브라우저 접속 포트 (웹페이지와 `/api/`) |
| `BACKEND_PORT` | 자동 | 백엔드 API 직접 호출용 포트 (브라우저 미사용) |
| `PADDLE_PDX_CACHE_HOME` | 자동 | 모델 저장 폴더 (비우면 저장소 안 `models/`) |
| `OCR_DEVICE` | 자동&nbsp;(기본값) | 추론 장치 `auto`(기본) · `cpu` · `gpu` |
| `OCR_MAX_IMAGE_MB` | 자동&nbsp;(기본값) | 이미지 한 장의 최대 크기 (MiB, 기본 10) |
| `OCR_IDLE_UNLOAD_SECONDS` | 600 | 마지막 OCR 처리가 끝난 뒤 모델을 내리기까지 기다리는 시간 (초, 양의 정수) |
| `COMPOSE_PATH_SEPARATOR` | 자동 | Compose 파일 경로 구분자 (GPU 구성일 때만 기록) |
| `COMPOSE_FILE` | 자동 | Compose 파일 목록 (GPU 구성일 때만 기록) |

* `PADDLE_PDX_CACHE_HOME`은 호스트의 절대 경로로, 컨테이너의 `/var/cache/paddleocr`에 연결해 컨테이너를 다시 만들어도 모델 재사용.
* `OCR_DEVICE`
  * `auto`는 GPU 구성에서 GPU가 보이면 GPU 사용, 그 밖에는 CPU 사용.
  * `cpu`는 GPU를 가리고 CPU 사용.
  * `gpu`는 GPU 구성과 사용 가능한 GPU가 필수이며, 조건이 맞지 않으면 모델 로딩 실패.
* `COMPOSE_FILE` · `COMPOSE_PATH_SEPARATOR`
  * setup이 Docker에서 NVIDIA GPU를 찾으면 `COMPOSE_FILE=docker-compose.yml:docker-compose.gpu.yml`과 `COMPOSE_PATH_SEPARATOR=:` 기록.
  * GPU를 찾지 못하면 두 줄을 지우고 CPU 구성 사용.
  * GPU를 쓰려면 호스트의 NVIDIA 드라이버와 Docker의 GPU 지원 필요.

# 포트 · 방화벽

* 실제 포트 번호는 `.env` 에 기록 (`grep _PORT .env` 로 확인).

| 서비스 | `.env` 변수 | 용도 | 개방 |
|---|---|---|---|
| Frontend | `FRONTEND_PORT` (tcp) | 웹페이지&nbsp;+&nbsp;API | 필요 |
| Backend | `BACKEND_PORT` (tcp) | API&nbsp;직접&nbsp;호출 | 불필요 |

* 개방 = 다른 기기에서 접속할 때 방화벽 개방 필요 여부.
* Frontend의 nginx가 화면 파일을 제공하고 `/api/` 요청을 backend로 전달.
* 브라우저는 화면과 API 모두 `FRONTEND_PORT` 하나로 접속.
* `BACKEND_PORT`는 다른 기기가 백엔드 API를 직접 호출할 때만 개방.
* Linux(ufw) 예 — `< >` 자리에 `.env` 의 실제 번호:

```bash
sudo ufw allow <FRONTEND_PORT>/tcp   # frontend (화면 + /api/)
```

# 주의

* **인증 없음**
  * `FRONTEND_PORT`와 `BACKEND_PORT` 중 어느 한쪽에라도 닿는 누구나 OCR 사용 가능.
  * 공개 배포 시 인증을 적용한 리버스 프록시 뒤에 배치하고 HTTPS도 앞단에서 처리.
* 서비스 시작 시 GPU를 사용하지 않고 모델 파일을 준비. 캐시가 비어 있으면 Hugging Face에서 약 1.9GB를 받고, 기존 파일은 재사용. setup은 `/api/health`의 `model_downloaded`가 `true`가 될 때까지 대기.
* 첫 OCR 요청에서 모델을 메모리에 올리고 그 이미지를 처리. 파일을 받는 중에 온 요청은 기다리며, 시작 시 받기에 실패하면 모델을 올리면서 다시 시도.
* 기본 10분 동안 새 요청이 없으면 모델 프로세스를 종료해 메모리를 반환. 그다음 요청은 `PADDLE_PDX_CACHE_HOME`에서 모델을 다시 올리는 시간만큼 더 걸림.
* CPU에서는 큰 이미지 한 장에 수 분 소요 (1602×1616 한 장 실측 기준 RTX 3090 약 4.8초 · GPU를 가린 CPU 추론 약 159초).
* nginx의 `/api/` 업로드 본문 한도는 11 MiB (`client_max_body_size 11m`).
* `OCR_MAX_IMAGE_MB`를 10보다 높일 때는 `frontend/nginx.conf`의 본문 한도도 올린 뒤 setup을 다시 실행해 frontend 이미지에 반영.
* 동시 요청은 한 번에 한 장씩 처리하며 대기열 개수 제한 없음.
