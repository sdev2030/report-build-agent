FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py schema.sql index.html ./
COPY report_agent ./report_agent

RUN useradd --user-group --create-home --uid 1000 reportagent \
    && mkdir -p /app/reports \
    && chown -R reportagent:reportagent /app/reports

ENV PYTHONDONTWRITEBYTECODE=1 \
    REPORT_OUT_DIR=/app/reports \
    REPORT_DB_PATH=/app/reports/reports.db \
    API_HOST=0.0.0.0 \
    API_PORT=8000

USER reportagent

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
