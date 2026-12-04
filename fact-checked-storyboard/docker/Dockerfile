# syntax=docker/dockerfile:1
# The question-to-video system in one image: the pipeline, the demo page (port 8770) and the video tools.
# GraphDB runs in its own container (see docker-compose.yml). Build from the fact-checked-storyboard folder:
#     docker compose -f docker/docker-compose.yml build
# Nothing private is copied in: the graph, the UMLS-based name files and the Groq key come in at run time.

# ---- 1. Lemo-Opuscar (github.com/lemomo-ai/lemo-opuscar), the video toolkit, at the version used on the laptop -------------
FROM node:24.18.0-bookworm-slim AS lemo
ARG LEMO_COMMIT=00a7f9ec99c8686265a8ca4ed9a3fdaaf27ea6f4
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates && rm -rf /var/lib/apt/lists/*
# only its toolkit (core/, tools/ and the files at the top), not the gallery of film styles
RUN git clone --filter=blob:none --no-checkout https://github.com/lemomo-ai/lemo-opuscar.git /opt/lemo-opuscar \
 && cd /opt/lemo-opuscar \
 && git sparse-checkout set --cone core tools \
 && git checkout --quiet "$LEMO_COMMIT" \
 && npm ci --omit=dev \
 && rm -rf .git

# ---- 2. the system ---------------------------------------------------------------------------------------------------------
FROM python:3.12.13-slim-trixie
ENV PYTHONUNBUFFERED=1 PYTHONUTF8=1 PYTHONIOENCODING=utf-8 \
    HF_HOME=/opt/hf \
    LEMO_OPUSCAR_HOME=/opt/lemo-opuscar \
    PLAYWRIGHT_BROWSERS_PATH=/opt/lemo-opuscar/browsers
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg curl ca-certificates && rm -rf /var/lib/apt/lists/*

# the video toolkit: Node (for the renderer), the headless browser that draws the frames, and the libraries it needs
COPY --from=lemo /usr/local/bin/node /usr/local/bin/node
COPY --from=lemo /opt/lemo-opuscar /opt/lemo-opuscar
RUN cd /opt/lemo-opuscar && node node_modules/playwright-core/cli.js install --with-deps chromium-headless-shell \
 && rm -rf /var/lib/apt/lists/*

# its Python: the Kokoro voice (model fetched by its own tool), the Whisper speech check (model fetched once here)
COPY docker/requirements-lemo.txt /tmp/requirements-lemo.txt
RUN python -m venv /opt/lemo-opuscar/.venv \
 && /opt/lemo-opuscar/.venv/bin/pip install --no-cache-dir -r /tmp/requirements-lemo.txt
RUN cd /opt/lemo-opuscar && sh tools/fetch.sh voice
RUN /opt/lemo-opuscar/.venv/bin/python -c "from faster_whisper import WhisperModel; WhisperModel('small.en', device='cpu', compute_type='int8')"

# the pipeline's Python, CPU only, and the MiniLM meaning model it reads from disk (local_files_only)
COPY docker/requirements.txt /tmp/requirements.txt
RUN python -m venv /opt/venv \
 && /opt/venv/bin/pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu \
 && /opt/venv/bin/pip install --no-cache-dir -r /tmp/requirements.txt
ENV PATH=/opt/venv/bin:$PATH
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/all-MiniLM-L6-v2')"
# every model is now in the image: never download at run time, so every run uses the same models
ENV HF_HUB_OFFLINE=1

# the code (Dockerfile.dockerignore keeps out data, runs, keys and local settings)
WORKDIR /app
COPY question_to_video/ /app/question_to_video/
COPY docker/check_reproduce.py docker/expected_facts.json /app/docker/

# inside Docker: GraphDB is the "graphdb" container, and the page listens on every address of this container
ENV GRAPHDB_ENDPOINT=http://graphdb:7200/repositories/dec1_guideline \
    GRAPHDB_WORKBENCH=http://localhost:7200 \
    DEMO_HOST=0.0.0.0 DEMO_PORT=8770
EXPOSE 8770
CMD ["python", "question_to_video/demo_page.py"]
