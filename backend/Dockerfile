FROM python:3.12-slim-bookworm
WORKDIR /srv/ocr
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY backend/requirements.txt .
ARG PADDLE_PACKAGE=paddlepaddle
RUN sed -i "s/^paddlepaddle-gpu==/${PADDLE_PACKAGE}==/" requirements.txt \
    && pip install --no-cache-dir -r requirements.txt
COPY backend/app ./app
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
