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


# Campos que describen la lectura, no datos de la persona: no cuentan como "datos leídos".
_META_FIELDS = {"illegible_fields", "side"}
# Por debajo de esto la foto no se da por buena aunque se haya reconocido el tipo. Las lecturas
# reales más pobres de `samples/` traen 6-8 (pasaportes con la MRZ cortada, reverso de INE); una
# credencial lejana que solo dejó reconocer "INE" trae 0 y salía como "Datos leídos".
MIN_DATA_FIELDS = 3


def _filled(data: ExtractionBase | None) -> int:
    if data is None:
        return 0
    return sum(v not in (None, "", []) for k, v in data.model_dump().items() if k not in _META_FIELDS)


def _control_verified(result: "ProcessResult") -> bool:
    """¿La lectura trae sus datos de control (MRZ del pasaporte, CURP de la INE) y cuadran con sus dígitos?"""
    if result.status == "rechazado" or result.data is None or result.classification is None:
        return False
    document_type = result.classification.document_type
    codes = {issue["code"] for issue in result.issues}
    if any(issue["severity"] == "error" for issue in result.issues):
        return False
    if document_type == DocumentType.PASAPORTE:
        # MRZ leída y cuadrada con sus dígitos de control.
        return bool(result.data.get("mrz_linea_2")) and not any(c.startswith("mrz_") for c in codes)
    if document_type == DocumentType.INE:
        # CURP leída, con formato y dígito verificador correctos.
        return bool(result.data.get("curp")) and not any(c.startswith("curp_") for c in codes)
    return False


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
        # Páginas verticales y PDF se leen más grandes (letra chica).
        portrait = document.shape[0] > document.shape[1]
        large = from_pdf or portrait
        page = self.ocr_engine.read(resize_for_ocr(document, target_long_side=2400 if large else 1600))
        parsed = parse_page(page, min_confidence=self.settings.ocr_min_confidence)
        if large and max(document.shape[:2]) < 2400 and parsed.classification.document_type != DocumentType.ACTA_NACIMIENTO \
                and not _control_verified(self._finish("ocr", blur, parsed.classification, parsed.data, [], None)):
            # Una imagen chica ampliada casi 3x a veces hace que el OCR voltee la MRZ; a otras sí
            # les sirve. Si la primera lectura no verificó sus datos de control, se lee a 1600 y
            # se queda la que los verifique o, si ninguna, la que traiga más campos.
            small = parse_page(self.ocr_engine.read(resize_for_ocr(document, target_long_side=1600)),
                               min_confidence=self.settings.ocr_min_confidence)
            small_result = self._finish("ocr", blur, small.classification, small.data, [], None)
            if _control_verified(small_result) or _filled(small.data) > _filled(parsed.data):
                parsed = small
        extra = [
            ValidationIssue(field, "ocr_baja_confianza", "Lectura con confianza baja; revisar manualmente.", "warning")
            for field in parsed.low_confidence_fields
        ]
        if not glare_reasons:
            return self._finish("ocr", blur, parsed.classification, parsed.data, extra, quality_info)

        # El detector de reflejo cuenta píxeles casi blancos, y eso también lo da el papel (actas,
        # escaneos con la página vacía del pasaporte). Por eso no rechaza solo: rechaza cuando,
        # además, los datos de control no se pudieron verificar.
        tolerated = {**quality_info, "ok": True, "reasons": [], "glare_tolerated": True}
        result = self._finish("ocr", blur, parsed.classification, parsed.data, extra, tolerated)
        if parsed.classification.document_type == DocumentType.ACTA_NACIMIENTO or _control_verified(result):
            return result
        return ProcessResult(status="rechazado", backend="ocr", blur=blur, quality=quality_info,
                             classification=parsed.classification, message=" ".join(glare_reasons))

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
        if _filled(data) < MIN_DATA_FIELDS:
            return ProcessResult(
                status="rechazado",
                message=(f"Datos insuficientes: solo se leyeron {_filled(data)} campos (mín. {MIN_DATA_FIELDS}). "
                         "El documento probablemente se ve pequeño o lejos en la foto."),
                **base,
            )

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
