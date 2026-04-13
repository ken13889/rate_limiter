FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml README.md LICENSE /app/
COPY src /app/src
COPY examples /app/examples

RUN pip install --no-cache-dir -e ".[redis,observability]"

CMD ["python", "examples/observability_demo.py"]
