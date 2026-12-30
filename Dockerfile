FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DOORGUARD_HEADLESS=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        liblapack-dev \
        libopenblas-dev \
        pkg-config \
        espeak \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt gunicorn

COPY attendance_poc.py config.py daily_database.py dashboard.py engine_v2.py face_engine.py register.py voice_announcer.py ./

RUN mkdir -p /data/captures /data/known_faces

EXPOSE 5000

CMD ["python", "attendance_poc.py"]
