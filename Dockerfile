FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

# Dependensi sistem minimal untuk kompilasi/runtime ilmiah
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY environment/requirements.txt /app/environment/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/environment/requirements.txt

COPY . /app
RUN chmod +x /app/run

EXPOSE 8501

CMD ["./run"]
