FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY backend/requirements.txt ./requirements.txt
RUN python -m pip install -r requirements.txt
COPY backend ./backend
COPY frontend ./frontend
COPY backend/models/ecg_rf_model.pkl ./backend/models/ecg_rf_model.pkl
EXPOSE 8000
CMD ["gunicorn", "--bind=0.0.0.0:8000", "--workers=1", "backend.wsgi:app"]
