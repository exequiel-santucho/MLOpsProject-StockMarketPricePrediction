FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY ggal_prefect_pipeline.py .

CMD ["python", "ggal_prefect_pipeline.py"]