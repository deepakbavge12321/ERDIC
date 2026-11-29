FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
ARG EXTRAS=""
COPY pyproject.toml alembic.ini ./
COPY src src
COPY migrations migrations
COPY evaluation evaluation
COPY scripts scripts
RUN if [ -n "$EXTRAS" ]; then pip install --no-cache-dir ".[${EXTRAS}]"; else pip install --no-cache-dir .; fi
EXPOSE 8000
CMD ["sh", "-c", "erdic initdb && exec erdic serve --host 0.0.0.0"]
