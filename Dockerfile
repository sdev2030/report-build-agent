FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py schema.sql index.html ./
COPY report_agent ./report_agent

ENV REPORT_OUT_DIR=/app/reports \
    REPORT_DB_PATH=/app/reports/reports.db \
    API_HOST=0.0.0.0 \
    API_PORT=8000

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
