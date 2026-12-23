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


# Campos que describen la lectura o el plástico, no datos de la persona: no cuentan como "datos
# leídos" (la licencia siempre trae título, entidad y las banderas de QR y firma).
_META_FIELDS = {"illegible_fields", "side", "documento", "entidad", "tiene_qr", "tiene_firma"}
# Por debajo de esto la foto no se da por buena aunque se haya reconocido el tipo. Las lecturas
# reales más pobres de `samples/` traen 6-8 (pasaportes con la MRZ cortada, reverso de INE); una
# credencial lejana que solo dejó reconocer "INE" trae 0 y salía como "Datos leídos".
MIN_DATA_FIELDS = 3

# Enderezado fino (el motor ya corrige 90/180/270°). Con el texto inclinado los renglones se
# cruzan y los parsers, que ubican valores por posición, toman el renglón vecino: medido en
# samples/, a 5° ya se perdían campos y a 10° algunos salían "ok" con datos de otro renglón.
# Desde SKEW_CORRECT_MIN se gira la imagen y se vuelve a leer; si tras eso el texto sigue más
# inclinado que SKEW_MAX_OK, el resultado no puede quedar "ok".
SKEW_CORRECT_MIN = 1.5
SKEW_MAX_OK = 3.0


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
    if document_type in (DocumentType.INE, DocumentType.LICENCIA_CONDUCIR):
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
    # Solo cuando la foto traía varias credenciales: un resultado completo por cada una, en orden de
    # lectura. Entonces el resultado de arriba es un resumen (sin `classification` ni `data`).
    documents: list[ProcessResult] = []


ProcessResult.model_rebuild()

# Documentos en papel: fondo blanco que el detector de reflejos confunde con brillo (no se rechazan
# por reflejo) y letra chica (no se intenta la relectura a 1600 px de las credenciales).
PAPER_TYPES = frozenset({DocumentType.ACTA_NACIMIENTO, DocumentType.ACTA_DEFUNCION, DocumentType.CARATULA_BANCARIA})

_DOCUMENT_NAMES = {
    DocumentType.INE: ("INE", "INE"),
    DocumentType.PASAPORTE: ("pasaporte", "pasaportes"),
    DocumentType.ACTA_NACIMIENTO: ("acta de nacimiento", "actas de nacimiento"),
    DocumentType.ACTA_DEFUNCION: ("acta de defunción", "actas de defunción"),
    DocumentType.CARATULA_BANCARIA: ("carátula bancaria", "carátulas bancarias"),
    DocumentType.LICENCIA_CONDUCIR: ("licencia para conducir", "licencias para conducir"),
}


def summarize_many(results: list[ProcessResult], blur: dict[str, Any]) -> ProcessResult:
    """Resumen de una foto con varias credenciales: el estatus empeora con la peor lectura."""
    statuses = {r.status for r in results}
    status: Status = ("ok" if statuses == {"ok"} else "rechazado" if statuses == {"rechazado"}
                      else "con_observaciones")
    counts: dict[DocumentType, int] = {}
    for r in results:
        if r.classification is not None and r.classification.document_type in _DOCUMENT_NAMES:
            counts[r.classification.document_type] = counts.get(r.classification.document_type, 0) + 1
    parts = [f"{n} {_DOCUMENT_NAMES[t][0 if n == 1 else 1]}" for t, n in counts.items()]
    listed = ", ".join(parts[:-1]) + f" y {parts[-1]}" if len(parts) > 1 else "".join(parts)
    rejected = sum(r.status == "rechazado" for r in results)
    message = f"Se encontraron {len(results)} documentos en la foto" + (f": {listed}." if listed else ".")
    if rejected:
        message += " 1 no se pudo leer." if rejected == 1 else f" {rejected} no se pudieron leer."
    return ProcessResult(status=status, backend="ocr", blur=blur, message=message, documents=results)


def _merge_license(best: Any, other: Any) -> Any:
    """Toma la mejor lectura de la licencia y le completa los campos vacíos con la otra."""
    data = best.data.model_copy()
    for name in type(data).model_fields:
        if name != "illegible_fields" and getattr(data, name) is None and getattr(other.data, name) is not None:
            setattr(data, name, getattr(other.data, name))
    data.illegible_fields = [f for f in data.illegible_fields if getattr(data, f, None) is None]
    low = [f for f in best.low_confidence_fields if getattr(best.data, f, None) is not None]
    low += [f for f in other.low_confidence_fields if getattr(best.data, f, None) is None and f not in low]
    return type(best)(best.classification, data, low, best.anchors or other.anchors)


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
        from preprocess import decode_image

        # Un PDF ya es una página plana: no se recorta ni se busca más de un documento.
        return self._process_image(decode_image(image_bytes), blur, from_pdf=from_pdf, split=not from_pdf)

    def _process_image(self, image: Any, blur: dict[str, Any], *, from_pdf: bool = False,
                       split: bool = False, card_crop: bool = False, min_short_side: int | None = None,
                       hint: DocumentType | None = None) -> ProcessResult:
        """Un documento (o, con `split`, una foto que puede traer varias credenciales).

        `card_crop`: la imagen ya es el recorte de una credencial ubicada por su título; no se le
        busca otro contorno (dentro del plástico encontraría la foto del titular).
        """
        from ocr_parsers import parse_page
        from preprocess import check_quality, crop_document, resize_for_ocr, rotate_image

        # Un PDF ya es una página plana: recortarla podría quedarse con un recuadro interno.
        document, cropped = (image, card_crop) if from_pdf or card_crop else crop_document(image)
        quality = check_quality(document, max_glare_ratio=self.settings.max_glare_ratio,
                                min_short_side=min_short_side or self.settings.min_doc_short_side)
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
        target = 2400 if large else 1600
        page = self.ocr_engine.read(resize_for_ocr(document, target_long_side=target))
        skew = page.skew()
        if abs(skew) >= SKEW_CORRECT_MIN:
            # Se gira la imagen completa (no solo la leída) para que los recortes por credencial y
            # la segunda lectura de la licencia partan ya del texto derecho. Los giros de 90° del
            # motor y este se pueden aplicar en cualquier orden: el ángulo medido sirve tal cual.
            document = rotate_image(document, skew)
            page = self.ocr_engine.read(resize_for_ocr(document, target_long_side=target))
        quality_info["skew_corrected"] = round(skew, 1) if abs(skew) >= SKEW_CORRECT_MIN else 0.0

        if split:
            from cards import card_regions, crop_cards

            regions = card_regions(page)
            if len(regions) >= 2:
                return self._process_many(crop_cards(document, page, regions), blur)
            if (len(regions) == 1 and regions[0].document_type == DocumentType.LICENCIA_CONDUCIR and not cropped
                    and regions[0].area < 0.8 * page.width * page.height):
                # Una licencia que el recorte por contorno no encontró (p. ej. sobre una mesa con
                # reflejos): se procesa su recorte, porque el folio, el QR y la letra del tipo se
                # ubican por posición dentro del plástico. (A la INE recortarla le quitaba datos.)
                # Si el recorte queda bajo la resolución mínima, se sigue con la foto completa.
                (_, card), = crop_cards(document, page, regions)
                if min(card.shape[:2]) >= self.settings.min_doc_short_side:
                    return self._process_image(card, blur, card_crop=True, hint=regions[0].document_type)

        parsed = parse_page(page, min_confidence=self.settings.ocr_min_confidence, image=page.image, hint=hint)
        if parsed.classification.document_type == DocumentType.LICENCIA_CONDUCIR:
            parsed = self._read_license(parsed, page, document, blur)
        elif large and max(document.shape[:2]) < 2400 and parsed.classification.document_type not in PAPER_TYPES \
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
        if abs(residual := page.skew()) > SKEW_MAX_OK:
            extra.append(ValidationIssue(
                "documento", "texto_inclinado",
                f"El texto quedó inclinado ({abs(residual):.0f}°) y algunos datos pueden venir del renglón "
                "vecino; revisar o tomar la foto derecha.", "warning"))
        if not glare_reasons:
            return self._finish("ocr", blur, parsed.classification, parsed.data, extra, quality_info)

        # El detector de reflejo cuenta píxeles casi blancos, y eso también lo da el papel (actas,
        # escaneos con la página vacía del pasaporte). Por eso no rechaza solo: rechaza cuando,
        # además, los datos de control no se pudieron verificar.
        tolerated = {**quality_info, "ok": True, "reasons": [], "glare_tolerated": True}
        result = self._finish("ocr", blur, parsed.classification, parsed.data, extra, tolerated)
        if parsed.classification.document_type in PAPER_TYPES or _control_verified(result):
            return result
        return ProcessResult(status="rechazado", backend="ocr", blur=blur, quality=quality_info,
                             classification=parsed.classification, message=" ".join(glare_reasons))

    def _read_license(self, first: Any, page: Any, document: Any, blur: dict[str, Any]) -> Any:
        """Segunda lectura de la licencia con las grecas blanqueadas, combinada campo por campo con la primera.

        Se parte de la imagen ya enderezada (una licencia fotografiada en horizontal queda vertical)
        y, como es vertical, se lee a 2400 px. El blanqueo ayuda con las fechas pero se come texto
        gris sobre rosa ("Licencia No."): por eso se combinan las dos lecturas y no se elige una.
        """
        from ocr_parsers import parse_page
        from preprocess import resize_for_ocr, suppress_background_pattern

        upright = page.image if page.image is not None else document
        upright = resize_for_ocr(upright, target_long_side=2400 if upright.shape[0] > upright.shape[1] else 1600)
        clean_page = self.ocr_engine.read(suppress_background_pattern(upright))
        clean_image = upright if clean_page.angle == 0 else clean_page.image  # QR y firma: sin blanquear
        clean = parse_page(clean_page, min_confidence=self.settings.ocr_min_confidence, image=clean_image)
        if clean.classification.document_type != DocumentType.LICENCIA_CONDUCIR or clean.data is None:
            return first
        first_ok = _control_verified(self._finish("ocr", blur, first.classification, first.data, [], None))
        clean_ok = _control_verified(self._finish("ocr", blur, clean.classification, clean.data, [], None))
        clean_wins = (clean_ok and not first_ok) or (clean_ok == first_ok and _filled(clean.data) > _filled(first.data))
        best, other = (clean, first) if clean_wins else (first, clean)
        merged = _merge_license(best, other)
        if merged.data.tipo is None:
            # La letra grande del tipo no la detecta el OCR a esta escala: se busca reducida.
            for source, image in ((clean, clean_image), (first, page.image)):
                if "curp" in source.anchors and image is not None:
                    if letter := self._license_type_letter(image, source.anchors["curp"]):
                        merged.data.tipo = letter
                        if "tipo" in merged.data.illegible_fields:
                            merged.data.illegible_fields.remove("tipo")
                        break
        return merged

    def _license_type_letter(self, image: Any, curp_box: tuple[float, float, float, float]) -> str | None:
        """Letra del tipo (A-E): en el diseño 2026 va grande, a la derecha de la CURP y hacia abajo.

        Se recorta esa zona y se lee reducida a un tercio, donde la letra ya mide como texto normal.
        """
        import cv2
        import re as _re

        from ocr_layout import fold

        x0, y0, x1, y1 = curp_box
        h = max(y1 - y0, 1)
        height, width = image.shape[:2]
        zone = image[int(max(y0 - h, 0)):int(min(y1 + 7 * h, height)), int(min(x1 - h, width)):width]
        if zone.size == 0:
            return None
        small = cv2.resize(zone, None, fx=1 / 3, fy=1 / 3, interpolation=cv2.INTER_AREA)
        pad = cv2.copyMakeBorder(small, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        for line in self.ocr_engine.read(pad).lines:
            text = fold(line.text).strip()
            if m := _re.fullmatch(r"([A-E]\d?)(?:\s*TIPO)?|TIPO\s*([A-E]\d?)", text):
                return m[1] or m[2]
        return None
    def _process_many(self, cards: list[tuple[DocumentType, Any]], blur: dict[str, Any]) -> ProcessResult:
        """Varias credenciales en la misma foto: cada recorte pasa por el flujo completo por separado.

        Con varias credenciales cada una ocupa poco de la foto: se acepta hasta 60 % de la resolución
        mínima (el OCR amplía el recorte). Si aun así no se lee, el resultado de esa credencial lo dice.
        """
        min_side = int(0.6 * self.settings.min_doc_short_side)
        results = [self._process_image(card, blur, card_crop=True, min_short_side=min_side, hint=kind)
                   for kind, card in cards]
        return summarize_many(results, blur)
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
