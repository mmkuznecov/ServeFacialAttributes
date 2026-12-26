FROM python:3.11-slim-bookworm AS build
WORKDIR /app
RUN pip install --no-cache-dir uv==0.7.9
COPY pyproject.toml uv.lock ./
ARG GEOMETRY=0
ARG NEURAL=0
RUN set -eu; extras=""; \
    if [ "$GEOMETRY" = 1 ]; then \
        apt-get update && apt-get install -y --no-install-recommends cmake g++ make; \
        extras="--extra geometry"; \
    fi; \
    if [ "$NEURAL" = 1 ]; then extras="$extras --extra neural"; fi; \
    uv sync --locked --no-dev --no-cache $extras
COPY src/analysis/registry.py src/analysis/face.py src/analysis/
COPY utils utils/
COPY models models/
RUN .venv/bin/python -m utils.download yunet && \
    if [ "$GEOMETRY" = 1 ]; then .venv/bin/python -m utils.download dlib_face_segmentation; fi && \
    chmod 0444 models/*/weights/*

FROM python:3.11-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=build /app /app
COPY src src/
COPY entrypoint.sh .
ENV PATH="/app/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 HOME=/tmp FACE_HOST=0.0.0.0
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=20s --timeout=5s CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health/ready', timeout=3)"
ENTRYPOINT ["sh", "entrypoint.sh"]
