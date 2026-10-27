# Stage 1: Build the React frontend
FROM node:20-alpine AS frontend-builder
WORKDIR /app/frontend

COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci

COPY frontend/ ./
RUN npm run build

# Stage 2: Python Backend & Unified Runtime
FROM python:3.11-slim

# Prevent Python from writing bytecode and buffer stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    TRANSFORMERS_CACHE=/home/user/.cache/huggingface/hub \
    TORCH_HOME=/home/user/.cache/torch

# Create non-root user (UID 1000) required by Hugging Face Spaces
RUN useradd -m -u 1000 user && \
    mkdir -p /home/user/.cache/huggingface /home/user/.cache/torch && \
    chown -R user:user /home/user

WORKDIR /app

# Install CPU-only PyTorch first to keep image lightweight
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Install application dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the all-MiniLM-L6-v2 model at build time for fast startup
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Copy backend, scripts, and configuration
COPY backend/ ./backend/
COPY ingest.py retrieve.py urls.txt pyrefly.toml ./

# Copy built frontend from Stage 1 into frontend/dist
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

# Run ingest.py at build time to create chroma_db. Build fails loudly if ingestion errors.
RUN python ingest.py

# Ensure all application files, cache, and chroma_db are owned by non-root user
RUN chown -R user:user /app /home/user

# Switch to non-root user
USER user

# Expose Hugging Face Spaces port
EXPOSE 7860

# Start unified server with uvicorn
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "7860"]
