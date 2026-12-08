FROM ghcr.io/astral-sh/uv:0.13.13 AS uv
FROM python:3.12-slim AS builder

COPY --from=uv /uv /bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --locked --no-dev --extra pdf --no-install-project
COPY src ./src
RUN uv sync --locked --no-dev --extra pdf --no-editable

FROM python:3.12-slim
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 DATA_DIR=/data
RUN groupadd --gid 10001 agent \
    && useradd --uid 10001 --gid 10001 --no-create-home agent \
    && mkdir /data && chown agent:agent /data
COPY --from=builder /app/.venv /app/.venv
USER agent
EXPOSE 8765
CMD ["personal-agent", "serve"]
