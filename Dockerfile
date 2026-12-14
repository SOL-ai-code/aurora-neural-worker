FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 && \
    pip install --no-cache-dir -r requirements.txt
COPY worker /app/worker
COPY model/*.py /app/model/
COPY model/checkpoints/language_020.pt /app/model/checkpoints/language_020.pt
COPY model/checkpoints/dialogue_022.pt /app/model/checkpoints/dialogue_022.pt
COPY model/checkpoints/visual_lessons_025c.pt /app/model/checkpoints/visual_lessons_025c.pt
COPY model_weights.zip /app/model_weights.zip
RUN python -m zipfile -e /app/model_weights.zip /app/model && rm /app/model_weights.zip
ENV PYTHONUNBUFFERED=1
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/api/health',timeout=3)" || exit 1
CMD ["uvicorn","worker.main:app","--host","0.0.0.0","--port","8080","--workers","1"]