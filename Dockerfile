FROM paddlepaddle/paddle:3.2.0-gpu-cuda11.8-cudnn8.9

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update && apt-get install -y \
    build-essential \
    poppler-utils \
    libglib2.0-0 \
    libgl1 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt


COPY . .

EXPOSE 8511

CMD ["streamlit", "run", "app/app.py", \
    "--server.address=0.0.0.0", \
    "--server.port=8501", \
    "--logger.level=debug"]
