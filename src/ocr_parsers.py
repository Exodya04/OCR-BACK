"""Clasificación y extracción por reglas a partir del OCR (sin IA).

Devuelven los mismos modelos que el modo Claude (`INEData`, `PassportData`), así que
`validators.py`, el servicio y la API no distinguen de dónde vinieron los datos.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from mrz import MRZResult, find_mrz
from ocr_layout import OcrLine, OcrPage, find_label, fold, lines_between, text_after_label, value_near
from schemas import DocumentClassification, DocumentType, INEData, PassportData
from validators import CURP_RE, curp_check_digit


@dataclass
class ParsedDocument:
    classification: DocumentClassification
    data: INEData | PassportData | None
    low_confidence_fields: list[str] = field(default_factory=list)


class _Tracker:
    """Registra qué campos salieron de cajas con confianza baja."""

    def __init__(self, min_confidence: float) -> None:
        self.min_confidence = min_confidence
        self.low: list[str] = []

    def use(self, field_name: str, *lines: OcrLine | None) -> None:
        if any(l is not None and l.confidence < self.min_confidence for l in lines):
            self.low.append(field_name)


# --------------------------------------------------------------------------- clasificación

_INE_KEYS = ("INSTITUTO NACIONAL ELECTORAL", "CREDENCIAL PARA VOTAR", "CLAVE DE ELECTOR")
_PASSPORT_KEYS = ("PASAPORTE", "PASSPORT")


def classify(page: OcrPage, mrz: MRZResult | None) -> DocumentClassification:
    text = fold(page.full_text())
    ine_score = sum(key in text for key in _INE_KEYS) +(2 if mrz and mrz.format == "TD1" and mrz.issuing_state == "MEX" else 0)
    passport_score = sum(key in text for key in _PASSPORT_KEYS) + (2 if mrz and mrz.format == "TD3" else 0)
    mean_conf = sum(l.confidence for l in page.lines) / len(page.lines) if page.lines else 0.0
    legible = mean_conf >= 0.6 and len(page.lines) >= 5

    if ine_score == 0 and passport_score == 0:
        return DocumentClassification(document_type=DocumentType.DESCONOCIDO, side="no_aplica", is_legible=legible,
                                      reason="No se encontraron textos de INE ni de pasaporte.")
    if ine_score >= passport_score:
        is_front = bool(find_label(page, r"\bNOMBRE\b") or find_label(page, r"DOMICILIO"))
        side = "anverso" if is_front else "reverso" if mrz else "no_aplica"
        return DocumentClassification(document_type=DocumentType.INE, side=side, is_legible=legible,
                                      reason=f"Textos de la credencial INE (puntaje {ine_score}).")
    return DocumentClassification(document_type=DocumentType.PASAPORTE, side="no_aplica", is_legible=legible,
                                  reason=f"Textos de pasaporte (puntaje {passport_score}).")


# --------------------------------------------------------------------------- utilidades

_TO_DIGIT = str.maketrans({"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6"})
_TO_ALPHA = str.maketrans({"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B", "6": "G"})


def _shape(value: str, pattern: str) -> str:
    """Corrige por posición: 'A' = letra, '9' = dígito, '.' = cualquiera. ('PELJ9O0517...' con '9' en pos. 5)."""
    return "".join(
        c.translate(_TO_ALPHA) if kind == "A" else c.translate(_TO_DIGIT) if kind == "9" else c
        for c, kind in zip(value, pattern)
    )


_CURP_SHAPE = "AAAA999999AAAAAA.9"
_CLAVE_SHAPE = "AAAAAA99999999A999"
_CLAVE_RE = re.compile(r"^[A-Z]{6}\d{8}[HMX]\d{3}$")


def _find_identifiers(page: OcrPage) -> tuple[tuple[str, OcrLine] | None, tuple[str, OcrLine] | None]:
    """Busca CURP y clave de elector en todas las cajas, corrigiendo O/0, I/1, etc. por posición."""
    curp: tuple[str, OcrLine] | None = None
    clave: tuple[str, OcrLine] | None = None
    for line in page.lines:
        compact = re.sub(r"[^A-Z0-9]", "", fold(line.text))
        compact = re.sub(r"^(CURP|CLAVEDEELECTOR|CLAVE)", "", compact)
        for start in range(0, max(len(compact) - 17, 0)):
            window = compact[start:start + 18]
            as_curp = _shape(window, _CURP_SHAPE)
            if CURP_RE.match(as_curp) and (curp is None or curp_check_digit(as_curp[:17]) == int(as_curp[17])):
                curp = (as_curp, line)
            as_clave = _shape(window, _CLAVE_SHAPE)
            if clave is None and _CLAVE_RE.match(as_clave) and not CURP_RE.match(as_curp):
                clave = (as_clave, line)
    return curp, clave


_MONTHS = {"ENE": 1, "JAN": 1, "FEB": 2, "MAR": 3, "ABR": 4, "APR": 4, "MAY": 5, "JUN": 6, "JUL": 7,
           "AGO": 8, "AUG": 8, "SEP": 9, "SEPT": 9, "OCT": 10, "NOV": 11, "DIC": 12, "DEC": 12}


def parse_date(text: str) -> str | None:
    """'17/05/1990', '17 05 1990', '17 MAY/MAY 1990', '17 ENE /JAN 1990' → '1990-05-17'."""
    t = fold(text)
    if m := re.search(r"(\d{2})\s*[/.\- ]\s*(\d{2})\s*[/.\- ]\s*(\d{4})", t):
        day, month, year = int(m[1]), int(m[2]), int(m[3])
    elif m := re.search(r"(\d{2})\s*([A-Z]{3,4})(?:\s*/\s*[A-Z]{3,4})?\s*(\d{4})", t):
        if m[2] not in _MONTHS:
            return None
        day, month, year = int(m[1]), _MONTHS[m[2]], int(m[3])
    else:
        return None
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def _label_value(page: OcrPage, pattern: str, value_regex: str, *, exclude: str | None = None) -> tuple[str | None, OcrLine | None]:
    """Valor de una etiqueta: primero en la misma caja, luego a la derecha o debajo."""
    label = find_label(page, pattern)
    if label is None:
        return None, None
    inline = re.search(value_regex, fold(text_after_label(label, pattern)))
    if inline:
        return inline.group(0), label
    near = value_near(page, label, exclude=exclude)
    if near is not None and (m := re.search(value_regex, fold(near.text))):
        return m.group(0), near
    return None, None


def _clean_name(text: str | None) -> str | None:
    if not text:
        return None
    cleaned = re.sub(r"[^A-ZÁÉÍÓÚÜÑ ]", "", text.upper()).strip()
    return re.sub(r"\s+", " ", cleaned) or None


# --------------------------------------------------------------------------- INE

_INE_LABELS = r"NOMBRE|DOMICILIO|CLAVE DE ELECTOR|CURP|REGISTRO|NACIMIENTO|SECCION|VIGENCIA|SEXO|EMISION|ESTADO|MUNICIPIO|LOCALIDAD"


def parse_ine(page: OcrPage, side: str, mrz: MRZResult | None, min_confidence: float) -> tuple[INEData, list[str]]:
    track = _Tracker(min_confidence)
    illegible: list[str] = []

    if side == "reverso":
        if mrz is None:
            illegible.append("mrz")
        paterno = materno = nombres = None
        if mrz:
            surnames = mrz.surnames.split(" ", 1)
            paterno = surnames[0] or None
            materno = surnames[1] if len(surnames) > 1 else None
            nombres = mrz.given_names or None
            if not mrz.checks_ok:
                track.low.append("mrz")
        # TODO: verificar tipo — confirmar con credenciales reales si la MRZ de la INE usa H/M o el M/F de ICAO.
        sexo = {"H": "H", "F": "M", "M": "M"}.get(mrz.sex) if mrz and mrz.sex else None
        data = INEData(
            illegible_fields=illegible, side="reverso", nombre=nombres, apellido_paterno=paterno,
            apellido_materno=materno, sexo=sexo, fecha_nacimiento=mrz.birth_date if mrz else None,
            domicilio=None, curp=None, clave_elector=None, anio_registro=None, seccion=None,
            vigencia=mrz.expiry_date[:4] if mrz and mrz.expiry_date else None,
            mrz=mrz.lines if mrz else None,
        )
        return data, track.low

    # Anverso
    name_label = find_label(page, r"^NOMBRE\b")
    address_label = find_label(page, r"DOMICILIO")
    clave_label = find_label(page, r"CLAVE DE ELECTOR")

    paterno = materno = nombres = None
    if name_label is not None:
        block = lines_between(page, name_label, address_label, max_lines=3)
        track.use("nombre", *block)
        texts = [_clean_name(l.text) for l in block]
        if len(texts) == 3:
            paterno, materno, nombres = texts
        elif len(texts) == 2:
            paterno, nombres = texts
            illegible.append("apellido_materno")
    else:
        illegible.append("nombre")

    domicilio = None
    if address_label is not None:
        block = lines_between(page, address_label, clave_label, max_lines=3)
        track.use("domicilio", *block)
        domicilio = " ".join(l.text.strip() for l in block) or None

    curp_hit, clave_hit = _find_identifiers(page)
    if curp_hit:
        track.use("curp", curp_hit[1])
    if clave_hit:
        track.use("clave_elector", clave_hit[1])

    birth_line = next((l for l in page.sorted_lines() if parse_date(l.text)), None)
    fecha_nacimiento = parse_date(birth_line.text) if birth_line else None
    track.use("fecha_nacimiento", birth_line)

    sexo, sexo_line = _label_value(page, r"SEXO", r"\b[HMX]\b", exclude=_INE_LABELS)
    seccion, seccion_line = _label_value(page, r"SECCION", r"\d{4}", exclude=_INE_LABELS)
    registro, registro_line = _label_value(page, r"REGISTRO", r"\d{4}(\s*\d{2})?", exclude=_INE_LABELS)
    track.use("sexo", sexo_line)
    track.use("seccion", seccion_line)
    track.use("anio_registro", registro_line)

    vigencia = None
    if m := re.search(r"(\d{4})\s*[-–]\s*(\d{4})", page.full_text()):
        vigencia = f"{m[1]} - {m[2]}"
    else:
        vigencia, vig_line = _label_value(page, r"VIGENCIA", r"\d{4}", exclude=_INE_LABELS)
        track.use("vigencia", vig_line)

    data = INEData(
        illegible_fields=illegible, side="anverso", nombre=nombres, apellido_paterno=paterno,
        apellido_materno=materno, sexo=sexo, fecha_nacimiento=fecha_nacimiento, domicilio=domicilio,
        curp=curp_hit[0] if curp_hit else None, clave_elector=clave_hit[0] if clave_hit else None,
        anio_registro=registro, seccion=seccion, vigencia=vigencia, mrz=None,
    )
    return data, track.low


# --------------------------------------------------------------------------- pasaporte

_PASSPORT_LABELS = (r"APELLIDO|SURNAME|NOMBRE|GIVEN|NACIONALIDAD|NATIONALITY|NACIMIENTO|BIRTH|SEXO|\bSEX\b|"
                    r"EXPEDICION|ISSUE|CADUCIDAD|EXPIRY|AUTORIDAD|AUTHORITY|PASAPORTE|PASSPORT|TIPO|TYPE|CLAVE|CODE")


def parse_passport(page: OcrPage, mrz: MRZResult | None, min_confidence: float) -> tuple[PassportData, list[str]]:
    track = _Tracker(min_confidence)
    illegible: list[str] = []
    if mrz is None or mrz.format != "TD3":
        mrz = None
        illegible.append("mrz")
    elif not mrz.checks_ok:
        track.low.append("mrz")

    def below(pattern: str, regex: str = r".+") -> tuple[str | None, OcrLine | None]:
        label = find_label(page, pattern)
        if label is None:
            return None, None
        near = value_near(page, label, right=False, exclude=_PASSPORT_LABELS)
        if near is not None and (m := re.search(regex, near.text.strip())):
            return m.group(0).strip(), near
        return None, None

    def date_below(pattern: str) -> tuple[str | None, OcrLine | None]:
        value, line = below(pattern)
        return (parse_date(value), line) if value else (None, None)

    numero, numero_line = below(r"PASAPORTE\s*/?\s*PASSPORT\s*N|PASSPORT\s*N|NO\.?\s*DE\s*PASAPORTE", r"[A-Z0-9]{6,9}")
    apellidos, apellidos_line = below(r"APELLIDOS|SURNAME")
    nombres, nombres_line = below(r"NOMBRES|GIVEN NAME")
    nacionalidad, nac_line = below(r"NACIONALIDAD|NATIONALITY")
    nacimiento, nacimiento_line = date_below(r"FECHA DE NACIMIENTO|DATE OF BIRTH")
    lugar, lugar_line = below(r"LUGAR DE NACIMIENTO|PLACE OF BIRTH")
    expedicion, exp_line = date_below(r"FECHA DE EXPEDICION|DATE OF ISSUE")
    caducidad, cad_line = date_below(r"FECHA DE CADUCIDAD|DATE OF EXPIRY")
    autoridad, aut_line = below(r"AUTORIDAD|AUTHORITY")

    for name, line in (("numero_pasaporte", numero_line), ("apellidos", apellidos_line), ("nombres", nombres_line),
                       ("nacionalidad", nac_line), ("fecha_nacimiento", nacimiento_line), ("lugar_nacimiento", lugar_line),
                       ("fecha_expedicion", exp_line), ("fecha_caducidad", cad_line), ("autoridad", aut_line)):
        track.use(name, line)

    # La zona visual tiene prioridad (conserva acentos y permite comparar contra la MRZ);
    # la MRZ rellena lo que el OCR visual no encontró.
    data = PassportData(
        illegible_fields=illegible,
        tipo=mrz.document_code if mrz else None,
        codigo_pais_emisor=mrz.issuing_state if mrz else None,
        numero_pasaporte=numero or (mrz.document_number if mrz else None),
        apellidos=_clean_name(apellidos) or (mrz.surnames if mrz else None),
        nombres=_clean_name(nombres) or (mrz.given_names if mrz else None),
        nacionalidad=(nacionalidad or (mrz.nationality if mrz else None)),
        fecha_nacimiento=nacimiento or (mrz.birth_date if mrz else None),
        sexo=mrz.sex if mrz and mrz.sex in ("M", "F", "X") else None,
        lugar_nacimiento=lugar,
        fecha_expedicion=expedicion,
        fecha_caducidad=caducidad or (mrz.expiry_date if mrz else None),
        autoridad=autoridad,
        mrz_linea_1=mrz.lines[0] if mrz else None,
        mrz_linea_2=mrz.lines[1] if mrz else None,
    )
    return data, track.low


# --------------------------------------------------------------------------- entrada


def parse_page(page: OcrPage, min_confidence: float = 0.8) -> ParsedDocument:
    mrz = find_mrz(page.rows())
    classification = classify(page, mrz)
    if classification.document_type == DocumentType.INE:
        data, low = parse_ine(page, classification.side, mrz, min_confidence)
    elif classification.document_type == DocumentType.PASAPORTE:
        data, low = parse_passport(page, mrz, min_confidence)
    else:
        return ParsedDocument(classification, None)
    return ParsedDocument(classification, data, low)
