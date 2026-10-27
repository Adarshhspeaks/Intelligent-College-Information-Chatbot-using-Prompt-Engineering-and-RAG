# Stage 1: Build the React frontend
FROM node:20-alpine AS frontend-builder
WORKDIR /app/frontend

COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci

COPY frontend/ ./
RUN npm run build

# Stage 2: Python Backend & Lightweight ONNX Runtime (Render 512 MB RAM compliant)
FROM python:3.11-slim

# Prevent Python from writing bytecode and buffer stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install application dependencies (onnxruntime, chromadb, fastapi, etc. - NO torch)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the ONNX all-MiniLM-L6-v2 model at build time for instant cold starts
RUN python -c "from chromadb.utils import embedding_functions; ef = embedding_functions.ONNXMiniLM_L6_V2(); ef(['download model warmup'])"

# Copy backend, scripts, and configuration
COPY backend/ ./backend/
COPY ingest.py retrieve.py urls.txt pyrefly.toml ./

# Copy built frontend from Stage 1 into frontend/dist
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

# Run ingest.py at build time to create chroma_db. Fail the build loudly on error.
RUN python ingest.py

# Expose Render default port
EXPOSE 10000

# Start unified server with single worker to keep memory well under 512 MB
CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]
