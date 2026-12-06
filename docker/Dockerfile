# Rampart: the REST API and the MCP endpoint. Build from the project root:
#   docker build -f docker/Dockerfile -t rampart .
#   docker build -f docker/Dockerfile --build-arg RAMPART_EXTRAS=evals -t rampart:evals .   # with DeepEval
FROM python:3.13-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN useradd --create-home --uid 10001 rampart
WORKDIR /app

# Dependencies first, so a source change does not reinstall them
FROM base AS deps
ARG RAMPART_EXTRAS=""
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".${RAMPART_EXTRAS:+[$RAMPART_EXTRAS]}"

FROM deps AS runtime
COPY data/signatures ./data/signatures
COPY data/evals ./data/evals
COPY data/corpus/*.pdf data/corpus/inventory.json ./data/corpus/
COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod 0755 /entrypoint.sh && mkdir -p /app/var && chown -R rampart:rampart /app/var
USER rampart
ENV RAMPART_HOME=/app RAMPART_LOG_FORMAT=json RAMPART_HOST=0.0.0.0 RAMPART_PORT=8765 \
    DEEPEVAL_TELEMETRY_OPT_OUT=1
VOLUME ["/app/var"]
EXPOSE 8765
# Healthy means ready: the runner is open and the corpus is indexed
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import os, sys, urllib.request; sys.exit(0 if urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"RAMPART_PORT\"]}/readyz', timeout=4).status == 200 else 1)"
ENTRYPOINT ["/entrypoint.sh"]
