"""Configuración del servicio, leída solo de variables de entorno (y de `.env` si existe)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

VALID_EFFORTS = ("low", "medium", "high", "xhigh", "max")


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "si", "sí", "on"}


@dataclass(frozen=True)
class Settings:
    api_key: str | None
    model: str
    effort: str
    max_tokens: int
    refusal_fallback: bool
    blur_threshold: float
    blur_normalize_max_side: int
    image_max_side: int
    max_upload_bytes: int
    # Motor de extracción: "ocr" (PaddleOCR + reglas, gratis y local) o "claude" (API de Anthropic).
    extractor_backend: str = "ocr"
    ocr_lang: str = "es"
    ocr_det_model: str | None = "PP-OCRv5_mobile_det"
    ocr_rec_model: str | None = "latin_PP-OCRv5_mobile_rec"
    ocr_enable_mkldnn: bool = True
    ocr_min_confidence: float = 0.8
    max_glare_ratio: float = 0.04
    min_doc_short_side: int = 500

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()  # no sobreescribe variables ya definidas en el entorno
        effort = os.getenv("ANTHROPIC_EFFORT", "medium").strip().lower()
        if effort not in VALID_EFFORTS:
            raise ValueError(f"ANTHROPIC_EFFORT inválido: {effort!r}; usa uno de {VALID_EFFORTS}")
        backend = os.getenv("EXTRACTOR_BACKEND", "ocr").strip().lower()
        if backend not in ("ocr", "claude"):
            raise ValueError(f"EXTRACTOR_BACKEND inválido: {backend!r}; usa 'ocr' o 'claude'")
        return cls(
            extractor_backend=backend,
            ocr_lang=os.getenv("OCR_LANG", "es"),
            # Vacíos = PaddleOCR elige los modelos según OCR_LANG.
            ocr_det_model=os.getenv("OCR_DET_MODEL", "PP-OCRv5_mobile_det") or None,
            ocr_rec_model=os.getenv("OCR_REC_MODEL", "latin_PP-OCRv5_mobile_rec") or None,
            ocr_enable_mkldnn=_env_bool("OCR_ENABLE_MKLDNN", True),
            ocr_min_confidence=float(os.getenv("OCR_MIN_CONFIDENCE", "0.8")),
            max_glare_ratio=float(os.getenv("MAX_GLARE_RATIO", "0.04")),
            min_doc_short_side=int(os.getenv("MIN_DOC_SHORT_SIDE", "500")),
            # Si no hay key, el SDK resuelve otras credenciales (p. ej. `ant auth login`).
            api_key=os.getenv("ANTHROPIC_API_KEY") or None,
            model=os.getenv("ANTHROPIC_MODEL", "claude-opus-5-5"),
            effort=effort,
            max_tokens=int(os.getenv("ANTHROPIC_MAX_TOKENS", "16000")),
            refusal_fallback=_env_bool("ANTHROPIC_REFUSAL_FALLBACK", True),
            blur_threshold=float(os.getenv("BLUR_THRESHOLD", "100.0")),
            blur_normalize_max_side=int(os.getenv("BLUR_NORMALIZE_MAX_SIDE", "1000")),
            image_max_side=int(os.getenv("IMAGE_MAX_SIDE", "2000")),
            max_upload_bytes=int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024))),
        )
