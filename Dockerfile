# Use official Python slim image
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Remove unnecessary files
RUN rm -rf /usr/local/lib/python3.11/site-packages/pandas/tests

ENTRYPOINT ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]