"""API HTTP mínima. Arranque: `uvicorn api:app --app-dir src --reload`.

Si existe `web/dist` (PWA compilada con `npm run build`), también se sirve en `/`, así la
app y la API comparten origen en producción y no hace falta CORS.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

import anthropic
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from blur_check import check_blur
from config import Settings
from extractor import ExtractionError, ExtractionRefusedError
from service import DocumentService, ProcessResult

logging.basicConfig(level=logging.INFO)

state: dict[str, object] = {}


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    settings = Settings.from_env()
    state["settings"] = settings
    state["service"] = DocumentService(settings)
    yield
    state.clear()


app = FastAPI(title="doc-extractor", version="0.1.0", lifespan=lifespan)

# Solo si la PWA se publica en otro dominio que la API: CORS_ORIGINS=https://app.ejemplo.mx,https://otra.mx
_cors_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]
if _cors_origins:
    app.add_middleware(CORSMiddleware, allow_origins=_cors_origins, allow_methods=["GET", "POST"], allow_headers=["*"])


async def _read_upload(file: UploadFile) -> bytes:
    settings: Settings = state["settings"]  # type: ignore[assignment]
    data = await file.read(settings.max_upload_bytes + 1)
    if not data:
        raise HTTPException(400, "Archivo vacío.")
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(413, f"El archivo excede {settings.max_upload_bytes} bytes.")
    return data


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/blur-check")
async def blur_check_endpoint(file: UploadFile = File(...)) -> dict[str, object]:
    settings: Settings = state["settings"]  # type: ignore[assignment]
    data = await _read_upload(file)
    try:
        return check_blur(data, settings.blur_threshold, settings.blur_normalize_max_side).to_dict()
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/v1/documents/extract", response_model=ProcessResult)
async def extract_document(file: UploadFile = File(...)) -> ProcessResult:
    service: DocumentService = state["service"]  # type: ignore[assignment]
    data = await _read_upload(file)
    try:
        return await service.process(data)
    except ValueError as exc:  # imagen ilegible para OpenCV/Pillow
        raise HTTPException(422, str(exc)) from exc
    except ExtractionRefusedError as exc:
        raise HTTPException(422, str(exc)) from exc
    except ExtractionError as exc:
        raise HTTPException(502, str(exc)) from exc
    except anthropic.RateLimitError as exc:
        raise HTTPException(429, "Límite de peticiones de Anthropic; reintenta más tarde.") from exc
    except anthropic.AuthenticationError as exc:
        raise HTTPException(500, "Credencial de Anthropic inválida o ausente.") from exc
    except anthropic.APIStatusError as exc:
        raise HTTPException(502, f"Error de la API de Anthropic ({exc.status_code}).") from exc
    except anthropic.APIConnectionError as exc:
        raise HTTPException(503, "No se pudo conectar con la API de Anthropic.") from exc


# PWA compilada (web/dist). Se monta al final para que las rutas de la API tengan prioridad.
_WEB_DIST = Path(os.getenv("WEB_DIST_DIR", Path(__file__).resolve().parents[1] / "web" / "dist"))
if _WEB_DIST.is_dir():
    app.mount("/", StaticFiles(directory=_WEB_DIST, html=True), name="web")
