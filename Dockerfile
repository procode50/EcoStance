FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    PORT=7860

WORKDIR /app

# Install CPU-only PyTorch first to keep the container lightweight for free cloud tiers
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch>=2.2

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Pre-cache MuRIL base encoder & tokenizer so cloud cold starts are fast and reliable
RUN python -c "from transformers import AutoTokenizer, AutoModel; AutoTokenizer.from_pretrained('google/muril-base-cased'); AutoModel.from_pretrained('google/muril-base-cased', use_safetensors=True)" \
    && chmod -R a+rX /app/.cache

EXPOSE 7860

CMD ["python", "app.py"]

