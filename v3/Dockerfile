FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends gcc g++ && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY matcher ./matcher
COPY config ./config

# CPU path: torch CPU wheel + faiss-cpu instead of hnswlib GPU-adjacent stack.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -e ".[embed]" faiss-cpu

ENV MATCHER_INPUT_ROOT=/data
VOLUME ["/data", "/app/output", "/app/state", "/app/.cache"]

ENTRYPOINT ["matcher"]
CMD ["--help"]
