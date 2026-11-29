# Arabic AI Voice Agent: container image
#
#   docker build -t arabic-voice-agent .
#   docker run --rm --env-file .env -p 8000:8000 arabic-voice-agent
#
# Optional local ASR (needs an NVIDIA GPU + a CUDA base image, see README):
#   docker build --build-arg WITH_ASR=1 -t arabic-voice-agent .

FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# libportaudio2: src/main.py imports `sounddevice`, which fails to import without it.
# (A container has no microphone or speaker; audio comes in over the WebSocket instead.)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libportaudio2 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies first so Docker can cache this layer.
COPY requirements.txt requirements-asr.txt ./
ARG WITH_ASR=0
RUN pip install -r requirements.txt \
    && if [ "$WITH_ASR" = "1" ]; then pip install -r requirements-asr.txt; fi

# Application code (see .dockerignore for what is left out)
COPY src ./src

# Run as a non-root user
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

# Secrets are NOT baked into the image: pass them at run time with --env-file or -e.
# Many hosts (Render, Railway, ...) set PORT themselves; 8000 is the local default.
ENV PORT=8000 \
    APP_MODULE=src.server:app
EXPOSE 8000

# src/server.py (FastAPI + WebSocket) is checklist item 2 and is not written yet.
# Until it exists, this command exits with "Could not import module".
# To check the image today, run:
#   docker run --rm --env-file .env arabic-voice-agent python -c "from src.brain.brain import Brain; print('ok')"
CMD ["sh", "-c", "uvicorn ${APP_MODULE} --host 0.0.0.0 --port ${PORT}"]
