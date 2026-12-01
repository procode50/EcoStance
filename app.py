"""Unified Web & API Entrypoint (FastAPI + Custom Web UI).

Serves:
- Custom Web Interface at `/` (Single Stance Analyzer, Integrated Gradients, Evaluation CSV generator)
- REST API endpoints at `/api/v1/*` and Swagger UI at `/docs`
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Default to CPU in container/cloud deployments unless USE_CUDA=true is explicitly set
if os.getenv("USE_CUDA", "false").lower() not in ("true", "1", "yes"):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from backend.main import app  # noqa: E402


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT") or "7860")
    print(f"[*] Starting Indic Climate Stance SLM server on http://0.0.0.0:{port}")
    uvicorn.run(app, host="0.0.0.0", port=port)
