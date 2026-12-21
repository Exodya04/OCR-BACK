"""Orquestación del flujo. Dos motores con la misma salida (`ProcessResult`):

Si llega un PDF, antes de todo se convierte su primera página en imagen (`pdf_input`).

- "ocr":    nitidez → recorte → reflejos/resolución → PaddleOCR → reglas + MRZ → validación.
- "claude": nitidez → preparación → clasificación (Claude) → extracción (Claude) → validación.
"""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from pydantic import BaseModel

from blur_check import check_blur
from config import Settings
from registry import CLASSIFIER_SYSTEM_PROMPT, DOCUMENT_SPECS
from schemas import DocumentClassification, DocumentType, ExtractionBase
from validators import ValidationIssue

Status = Literal["ok", "con_observaciones", "rechazado"]


class ProcessResult(BaseModel):
    status: Status
    backend: str
    blur: dict[str, Any]
    quality: dict[str, Any] | None = None
    classification: DocumentClassification | None = None
    data: dict[str, Any] | None = None
    issues: list[dict[str, str]] = []
    message: str


class DocumentService:
    def __init__(self, settings: Settings | None = None, extractor: Any = None, ocr_engine: Any = None) -> None:
        self.settings = settings or Settings.from_env()
        self._extractor = extractor
        self._ocr_engine = ocr_engine

    # Los motores se crean al primer uso: así el modo OCR no exige credencial de Anthropic
    # y el modo Claude no carga los modelos de PaddleOCR.
    @property
    def extractor(self):
        if self._extractor is None:
            from extractor import DocumentExtractor
            self._extractor = DocumentExtractor(self.settings)
        return self._extractor

    @property
    def ocr_engine(self):
        if self._ocr_engine is None:
            from ocr_engine import PaddleOcrEngine
            self._ocr_engine = PaddleOcrEngine(
                lang=self.settings.ocr_lang,
                det_model=self.settings.ocr_det_model,
                rec_model=self.settings.ocr_rec_model,
                enable_mkldnn=self.settings.ocr_enable_mkldnn,
            )
        return self._ocr_engine

    async def process(self, image_bytes: bytes) -> ProcessResult:
        from pdf_input import is_pdf, pdf_first_page_to_png

        backend = self.settings.extractor_backend
        # 0. Un PDF (p. ej. el acta descargada del portal) se convierte en imagen de su 1.ª página.
        from_pdf = is_pdf(image_bytes)
        if from_pdf:
            image_bytes = await asyncio.to_thread(pdf_first_page_to_png, image_bytes)
        # 1. Filtro barato y local, común a los dos motores.
        blur = check_blur(
            image_bytes,
            threshold=self.settings.blur_threshold,
            normalize_max_side=self.settings.blur_normalize_max_side,
        )
        if blur.is_blurry:
            return ProcessResult(status="rechazado", backend=backend, blur=blur.to_dict(), message=blur.reason)

        if backend == "ocr":
            # PaddleOCR es síncrono y pesado: se corre fuera del event loop.
            return await asyncio.to_thread(self._process_ocr, image_bytes, blur.to_dict(), from_pdf)
        return await self._process_claude(image_bytes, blur.to_dict())

    # ------------------------------------------------------------------ OCR local

    def _process_ocr(self, image_bytes: bytes, blur: dict[str, Any], from_pdf: bool = False) -> ProcessResult:
        from ocr_parsers import parse_page
        from preprocess import check_quality, crop_document, decode_image, resize_for_ocr

        image = decode_image(image_bytes)
        # Un PDF ya es una página plana: recortarla podría quedarse con un recuadro interno.
        document, cropped = (image, False) if from_pdf else crop_document(image)
        quality = check_quality(document, max_glare_ratio=self.settings.max_glare_ratio,
                                min_short_side=self.settings.min_doc_short_side)
        quality_info = {**quality.to_dict(), "document_cropped": cropped}
        glare_reasons = [r for r in quality.reasons if r.startswith("Reflejo")]
        other_reasons = [r for r in quality.reasons if r not in glare_reasons]
        if other_reasons:
            return ProcessResult(status="rechazado", backend="ocr", blur=blur, quality=quality_info,
                                 message=" ".join(quality.reasons))

        # El papel (actas) es blanco y el detector de reflejos lo confunde con brillo: el
        # reflejo solo descalifica credenciales plásticas y pasaportes, y eso se sabe tras leer.
        portrait = document.shape[0] > document.shape[1]
        page = self.ocr_engine.read(resize_for_ocr(document, target_long_side=2400 if from_pdf or portrait else 1600))
        parsed = parse_page(page, min_confidence=self.settings.ocr_min_confidence)
        is_paper = parsed.classification.document_type == DocumentType.ACTA_NACIMIENTO
        if glare_reasons and not is_paper:
            return ProcessResult(status="rechazado", backend="ocr", blur=blur, quality=quality_info,
                                 classification=parsed.classification, message=" ".join(glare_reasons))
        if glare_reasons:
            quality_info = {**quality_info, "ok": True, "reasons": []}
        extra = [
            ValidationIssue(field, "ocr_baja_confianza", "Lectura con confianza baja; revisar manualmente.", "warning")
            for field in parsed.low_confidence_fields
        ]
        return self._finish("ocr", blur, parsed.classification, parsed.data, extra, quality_info)

    # ------------------------------------------------------------------ Claude

    async def _process_claude(self, image_bytes: bytes, blur: dict[str, Any]) -> ProcessResult:
        from image_utils import prepare_image

        image = prepare_image(image_bytes, max_side=self.settings.image_max_side)
        classification = await self.extractor.extract(
            image_b64=image.data_b64, media_type=image.media_type,
            system_prompt=CLASSIFIER_SYSTEM_PROMPT, output_model=DocumentClassification,
        )
        spec = DOCUMENT_SPECS.get(classification.document_type)
        data = None
        if spec is not None and classification.is_legible:
            data = await self.extractor.extract(
                image_b64=image.data_b64, media_type=image.media_type,
                system_prompt=spec.system_prompt, output_model=spec.output_model,
            )
        return self._finish("claude", blur, classification, data, [], None)

    # ------------------------------------------------------------------ común

    def _finish(
        self, backend: str, blur: dict[str, Any], classification: DocumentClassification,
        data: ExtractionBase | None, extra_issues: list[ValidationIssue], quality: dict[str, Any] | None,
    ) -> ProcessResult:
        base = dict(backend=backend, blur=blur, quality=quality, classification=classification)
        spec = DOCUMENT_SPECS.get(classification.document_type)
        if classification.document_type == DocumentType.DESCONOCIDO or spec is None:
            return ProcessResult(status="rechazado", message=f"Documento no soportado: {classification.reason}", **base)
        if not classification.is_legible or data is None:
            return ProcessResult(status="rechazado", message=f"Documento ilegible: {classification.reason}", **base)

        issues = spec.validate(data) + extra_issues
        has_errors = any(issue.severity == "error" for issue in issues)
        return ProcessResult(
            status="con_observaciones" if issues else "ok",
            data=data.model_dump(),
            issues=[issue.to_dict() for issue in issues],
            message=(
                "Extracción con errores de validación; requiere revisión." if has_errors
                else "Extracción con advertencias." if issues
                else "Extracción válida."
            ),
            **base,
        )
