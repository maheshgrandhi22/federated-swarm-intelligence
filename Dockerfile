FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV OMP_NUM_THREADS=1
ENV MKL_NUM_THREADS=1

WORKDIR /app

COPY requirements-edge.txt .

RUN pip install --no-cache-dir -r requirements-edge.txt

COPY src/ ./src/

RUN mkdir -p /app/output \
    && useradd --uid 10001 --create-home edgeuser \
    && chown -R edgeuser:edgeuser /app

USER 10001:10001

CMD ["python", "-m", "src.clients.docker_worker"]
