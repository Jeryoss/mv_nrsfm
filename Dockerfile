FROM ghcr.io/astral-sh/uv:0.12.5 AS uv
FROM python:3.12-slim-bookworm
COPY --from=uv /uv /uvx /bin/
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 PYTHONDONTWRITEBYTECODE=1 \
    NRSFM_HOME=/state OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    UV_CACHE_DIR=/tmp/uv-cache MPLCONFIGDIR=/tmp/matplotlib
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/tmp/uv-cache uv sync --frozen --extra studio --no-install-project
COPY README.md LICENSE THIRD_PARTY_NOTICES.md ./
COPY src ./src
COPY tests ./tests
COPY scripts ./scripts
RUN uv sync --frozen --extra studio && mkdir /state && chown 1000:1000 /state
ENV XDG_CACHE_HOME=/state/cache UV_CACHE_DIR=/tmp/uv-runtime-cache
USER 1000:1000
EXPOSE 8770
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8770/api/health', timeout=4)"]
ENTRYPOINT ["uv", "run", "--frozen", "--no-sync"]
CMD ["nrsfm-pose", "serve", "--host", "0.0.0.0", "--port", "8770"]
