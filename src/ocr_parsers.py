"""Clasificación y extracción por reglas a partir del OCR (sin IA).

Devuelven los mismos modelos que el modo Claude (`INEData`, `PassportData`), así que
`validators.py`, el servicio y la API no distinguen de dónde vinieron los datos.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from typing import TYPE_CHECKING

from mrz import MRZResult, find_mrz
from ocr_layout import OcrLine, OcrPage, find_label, fold, lines_between, text_after_label, value_near
from schemas import (
    BankStatementData,
    BirthCertificateData,
    DeathCertificateData,
    DocumentClassification,
    DocumentType,
    DriverLicenseData,
    INEData,
    PassportData,
)
from schemas.driver_license import CDMX, DOCUMENT_NAME
from validators import BANK_CODES, CURP_RE, LICENSE_NUMBER_RE, clabe_check_digit, curp_check_digit

if TYPE_CHECKING:
    import numpy as np


@dataclass
class ParsedDocument:
    classification: DocumentClassification
    data: INEData | PassportData | BirthCertificateData | DriverLicenseData | None
    low_confidence_fields: list[str] = field(default_factory=list)
    # Cajas útiles para una segunda mirada del servicio (p. ej. la CURP de la licencia).
    anchors: dict[str, tuple[float, float, float, float]] = field(default_factory=dict)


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
_ACTA_KEYS = ("ACTA DE NACIMIENTO", "REGISTRO CIVIL", "IDENTIFICADOR ELECTRONICO", "DATOS DE FILIACION",
              "PERSONA REGISTRADA")
# Las dos actas comparten el encabezado del Registro Civil; estas solo salen en la de defunción.
_DEATH_KEYS = ("ACTA DE DEFUNCION", "FALLECID", "FINADO", "DATOS DE LA DEFUNCION", "FECHA DE DEFUNCION", "CADAVER")
_BIRTH_ONLY_KEYS = ("ACTA DE NACIMIENTO", "DATOS DE FILIACION", "PERSONA REGISTRADA")


_BANK_KEYS = ("CLABE", "INTERBANCARIA", "ESTADO DE CUENTA", "NUMERO DE CUENTA", "NO. DE CUENTA", "SUCURSAL",
              "SALDO", "TITULAR", "MOVIMIENTOS")


_LICENSE_TITLE = r"LICENCIA\s*(?:PARA|DE)?\s*CONDUCIR"
_LICENSE_KEYS = ("PERMANENTE", "CAPITAL DE LA TRANSFORMACION", "CIUDAD DE MEXICO")


def classify(page: OcrPage, mrz: MRZResult | None) -> DocumentClassification:
    text = fold(page.full_text())
    ine_score = sum(key in text for key in _INE_KEYS) +(2 if mrz and mrz.format == "TD1" and mrz.issuing_state == "MEX" else 0)
    passport_score = sum(key in text for key in _PASSPORT_KEYS) + (2 if mrz and mrz.format == "TD3" else 0)
    acta_score = sum(key in text for key in _ACTA_KEYS + _DEATH_KEYS)
    # Una CLABE con su dígito de control es la señal más fuerte; el nombre del banco suma uno.
    bank_score = (sum(key in text for key in _BANK_KEYS) + (3 if find_clabe(page)[2] else 0)
                  + any(alias in text for _, aliases in BANK_CODES.values() for alias in aliases))
    # El título es obligatorio: "CIUDAD DE MEXICO" o "PERMANENTE" solos también salen en un domicilio o un acta.
    license_title = bool(re.search(_LICENSE_TITLE, text))
    license_score = (2 + sum(key in text for key in _LICENSE_KEYS) + bool(re.search(r"\bTIPO\s*[A-E]\b", text))
                     if license_title else 0)
    mean_conf = sum(l.confidence for l in page.lines) / len(page.lines) if page.lines else 0.0
    legible = mean_conf >= 0.6 and len(page.lines) >= 5

    if bank_score >= 3 and bank_score > max(ine_score, passport_score, acta_score, license_score):
        return DocumentClassification(document_type=DocumentType.CARATULA_BANCARIA, side="no_aplica",
                                      is_legible=legible, reason=f"Textos de carátula bancaria (puntaje {bank_score}).")
    if ine_score == 0 and passport_score == 0 and acta_score == 0 and license_score == 0:
        return DocumentClassification(document_type=DocumentType.DESCONOCIDO, side="no_aplica", is_legible=legible,
                                      reason="No se encontraron textos de INE, pasaporte, acta, licencia ni carátula bancaria.")
    if license_score > max(ine_score, passport_score, acta_score):
        return DocumentClassification(document_type=DocumentType.LICENCIA_CONDUCIR, side="anverso", is_legible=legible,
                                      reason=f"Textos de licencia para conducir (puntaje {license_score}).")
    if acta_score > max(ine_score, passport_score):
        # El título decide; sin título (no se leyó), los textos propios de cada acta. Un acta de
        # nacimiento puede traer "defunción" en sus anotaciones, por eso no basta con esa palabra.
        death = sum(key in text for key in _DEATH_KEYS)
        birth = sum(key in text for key in _BIRTH_ONLY_KEYS)
        is_death = ("ACTA DE DEFUNCION" in text) if ("ACTA DE DEFUNCION" in text) != ("ACTA DE NACIMIENTO" in text) \
            else death > birth
        if is_death:
            return DocumentClassification(document_type=DocumentType.ACTA_DEFUNCION, side="no_aplica",
                                          is_legible=legible, reason=f"Textos de acta de defunción (puntaje {acta_score}).")
        return DocumentClassification(document_type=DocumentType.ACTA_NACIMIENTO, side="no_aplica", is_legible=legible,
                                      reason=f"Textos de acta de nacimiento (puntaje {acta_score}).")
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


def _find_curps(lines: list[OcrLine]) -> list[tuple[str, OcrLine]]:
    """Todas las CURP válidas (formato + dígito verificador) en esas cajas, en orden de lectura.

    Se ignoran las cajas con '<' (renglones de MRZ), que contienen fragmentos de CURP."""
    hits: list[tuple[str, OcrLine]] = []
    for line in lines:
        if "<" in line.text:
            continue
        compact = re.sub(r"[^A-Z0-9]", "", fold(line.text))
        for start in range(0, max(len(compact) - 17, 0)):
            candidate = _shape(compact[start:start + 18], _CURP_SHAPE)
            if CURP_RE.match(candidate) and curp_check_digit(candidate[:17]) == int(candidate[17]):
                if all(candidate != h[0] for h in hits):
                    hits.append((candidate, line))
                break
    return hits


_MONTHS = {"ENE": 1, "JAN": 1, "FEB": 2, "MAR": 3, "ABR": 4, "APR": 4, "MAY": 5, "JUN": 6, "JUL": 7,
           "AGO": 8, "AUG": 8, "SEP": 9, "SEPT": 9, "OCT": 10, "NOV": 11, "DIC": 12, "DEC": 12}


def parse_date(text: str) -> str | None:
    """'17/05/1990', '17 05 1990', '17 MAY/MAY 1990', '17 ENE /JAN 1990', '17 DE MAYO DE 1990' → '1990-05-17'."""
    t = fold(text)
    if m := re.search(r"\b(\d{4})\s*[/.\-]\s*(\d{2})\s*[/.\-]\s*(\d{2})\b", t):  # ya viene como YYYY-MM-DD
        year, month, day = int(m[1]), int(m[2]), int(m[3])
    elif m := re.search(r"(\d{1,2})\s*[/.\- ]\s*(\d{2})\s*[/.\- ]\s*(\d{4})", t):
        day, month, year = int(m[1]), int(m[2]), int(m[3])
    elif m := re.search(r"(\d{1,2})\s*(?:DE\s+)?([A-Z]{3,10})(?:\s*/\s*[A-Z]{3,4})?\s*(?:DEL?\s+)?(\d{4})", t):
        month = _MONTHS.get(m[2][:4]) or _MONTHS.get(m[2][:3])
        if month is None:
            return None
        day, year = int(m[1]), int(m[3])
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
    # A la derecha y, si lo de la derecha no tiene la forma del valor (p. ej. otra columna), debajo.
    for near in (value_near(page, label, below=False, exclude=exclude), value_near(page, label, right=False, exclude=exclude)):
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

    curps = _find_curps(page.sorted_lines())
    curp, curp_line = curps[0] if curps else (None, None)

    for name, line in (("numero_pasaporte", numero_line), ("apellidos", apellidos_line), ("nombres", nombres_line),
                       ("nacionalidad", nac_line), ("fecha_nacimiento", nacimiento_line), ("lugar_nacimiento", lugar_line),
                       ("fecha_expedicion", exp_line), ("fecha_caducidad", cad_line), ("autoridad", aut_line),
                       ("curp", curp_line)):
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
        curp=curp,
        mrz_linea_1=mrz.lines[0] if mrz else None,
        mrz_linea_2=mrz.lines[1] if mrz else None,
    )
    return data, track.low


# --------------------------------------------------------------------------- acta de nacimiento

_ACTA_LABELS = (r"NOMBRE|APELLIDO|SEXO|FECHA DE|LUGAR DE|ENTIDAD|MUNICIPIO|OFICIALIA|LIBRO|NUMERO DE ACTA|"
                r"NACIONALIDAD|CURP|CLAVE UNICA|IDENTIFICADOR|DATOS DE|PADRE|MADRE|PROGENITOR|ACTA DE NACIMIENTO|"
                r"REGISTRO CIVIL|ANOTACIONES|CERTIFICA|\bEDAD\b|DEFUNCION|FALLECI|FINADO|PARENTESCO|ESTADO CIVIL|"
                r"DECLARANTE|INFORMANTE|CONYUGE|FOLIO|CAUSA|DESTINO|\bHORA\b|TESTIGO")
_PARENT_HEADER = r"^(PADRE|MADRE|PROGENITORA?\s*[12]?|DATOS DEL (PADRE|PROGENITOR)|DATOS DE LA (MADRE|PROGENITORA))\b"


@dataclass(frozen=True)
class _Region:
    """Zona de la página donde buscar etiquetas (las del registrado no se mezclan con las de los padres)."""
    x0: float = float("-inf")
    y0: float = float("-inf")
    x1: float = float("inf")
    y1: float = float("inf")

    def __contains__(self, line: OcrLine) -> bool:
        return self.y0 <= line.cy < self.y1 and self.x0 - 5 <= line.x0 < self.x1


def _in_region(page: OcrPage, region: _Region) -> list[OcrLine]:
    return [l for l in page.sorted_lines() if l in region]


def _value_in(page: OcrPage, region: _Region, pattern: str, value_regex: str = r".+") -> tuple[str | None, OcrLine | None]:
    """Valor de una etiqueta dentro de la región: en la misma caja, a la derecha o debajo."""
    regex = re.compile(pattern)
    label = next((l for l in _in_region(page, region) if regex.search(fold(l.text))), None)
    if label is None:
        return None, None
    inline = text_after_label(label, pattern).strip()
    if inline and (m := re.search(value_regex, fold(inline))):
        return inline[m.start():m.end()].strip(), label
    near = value_near(page, label, exclude=_ACTA_LABELS)
    if near is not None and near in region and (m := re.search(value_regex, fold(near.text))):
        return near.text.strip()[m.start():m.end()].strip(), near
    return None, None


def _digits_only(text: str | None) -> str | None:
    if not text:
        return None
    digits = re.sub(r"\D", "", fold(text).translate(_TO_DIGIT))
    return digits or None


def _person_name(page: OcrPage, region: _Region, track: _Tracker, field: str) -> tuple[str | None, str | None, str | None]:
    """(nombres, primer apellido, segundo apellido) con las etiquetas del formato único."""
    nombres, l1 = _value_in(page, region, r"NOMBRE\(?S?\)?")
    primero, l2 = _value_in(page, region, r"PRIMER APELLIDO|APELLIDO PATERNO")
    segundo, l3 = _value_in(page, region, r"SEGUNDO APELLIDO|APELLIDO MATERNO")
    track.use(field, l1, l2, l3)
    return _clean_name(nombres), _clean_name(primero), _clean_name(segundo)


def _parent_regions(page: OcrPage, top: float, bottom: float) -> list[_Region]:
    """Una región por progenitor: apilados (uno debajo del otro) o en dos columnas."""
    regex = re.compile(_PARENT_HEADER)
    headers = [l for l in page.sorted_lines() if top <= l.cy < bottom and regex.search(fold(l.text).strip())]
    if not headers:
        return [_Region(y0=top, y1=bottom)] if bottom > top else []
    headers = headers[:2]
    if len(headers) == 2 and abs(headers[0].cy - headers[1].cy) < headers[0].height:  # misma fila: columnas
        left, right = sorted(headers, key=lambda l: l.x0)
        return [_Region(x1=right.x0, y0=left.y0, y1=bottom), _Region(x0=right.x0, y0=right.y0, y1=bottom)]
    return [
        _Region(y0=h.y0, y1=headers[i + 1].y0 if i + 1 < len(headers) else bottom) for i, h in enumerate(headers)
    ]


def parse_birth_certificate(page: OcrPage, min_confidence: float) -> tuple[BirthCertificateData, list[str]]:
    track = _Tracker(min_confidence)
    illegible: list[str] = []

    filiacion = find_label(page, r"DATOS DE FILIACION|FILIACION")
    closing = find_label(page, r"ANOTACIONES|CERTIFICA|FIRMA ELECTRONICA|CADENA ORIGINAL")
    split_y = filiacion.y0 if filiacion is not None else float("inf")
    end_y = closing.y0 if closing is not None and closing.y0 > split_y else float("inf")
    registered = _Region(y1=split_y)

    # Persona registrada
    nombres, primero, segundo = _person_name(page, registered, track, "nombres")
    if nombres is None and primero is None:
        illegible.append("nombres")

    sexo_raw, sexo_line = _value_in(page, registered, r"\bSEXO\b", r"HOMBRE|MUJER|\b[HMF]\b")
    sexo = {"HOMBRE": "H", "H": "H", "MUJER": "M", "M": "M", "F": "M"}.get(fold(sexo_raw or ""))
    nacimiento_raw, nac_line = _value_in(page, registered, r"FECHA DE NACIMIENTO")
    lugar, lugar_line = _value_in(page, registered, r"LUGAR DE NACIMIENTO")
    entidad, entidad_line = _value_in(page, registered, r"ENTIDAD DE REGISTRO|ENTIDAD FEDERATIVA")
    municipio, mun_line = _value_in(page, registered, r"MUNICIPIO DE REGISTRO|\bMUNICIPIO\b")
    oficialia, ofi_line = _value_in(page, registered, r"OFICIALIA", r"[0-9OIL]{1,5}")
    registro_raw, reg_line = _value_in(page, registered, r"FECHA DE REGISTRO")
    libro, libro_line = _value_in(page, registered, r"\bLIBRO\b", r"[0-9OIL]{1,6}")
    numero_acta, acta_line = _value_in(page, registered, r"(NUMERO DE ACTA|NO\.? DE ACTA|\bACTA\b(?! DE NACIMIENTO))", r"[0-9OIL]{1,8}")
    ident_raw, ident_line = _value_in(page, _Region(), r"IDENTIFICADOR ELECTRONICO", r"[0-9OIL ]{8,}")

    curps = _find_curps(_in_region(page, registered))
    curp, curp_line = curps[0] if curps else (None, None)

    for name, line in (("sexo", sexo_line), ("fecha_nacimiento", nac_line), ("lugar_nacimiento", lugar_line),
                       ("entidad_registro", entidad_line), ("municipio_registro", mun_line), ("oficialia", ofi_line),
                       ("fecha_registro", reg_line), ("libro", libro_line), ("numero_acta", acta_line),
                       ("identificador_electronico", ident_line), ("curp", curp_line)):
        track.use(name, line)

    # Progenitores
    parents: list[dict[str, str | None]] = []
    for i, region in enumerate(_parent_regions(page, split_y, end_y)[:2], start=1):
        p_nombres, p_primero, p_segundo = _person_name(page, region, track, f"progenitor_{i}_nombre")
        if not any((p_nombres, p_primero, p_segundo)):
            # Algunas actas ponen el nombre completo junto a "PADRE:" / "MADRE:".
            full, full_line = _value_in(page, region, _PARENT_HEADER)
            track.use(f"progenitor_{i}_nombre", full_line)
            p_nombres = _clean_name(full)
        nac, nac_l = _value_in(page, region, r"NACIONALIDAD")
        track.use(f"progenitor_{i}_nacionalidad", nac_l)
        p_curps = _find_curps(_in_region(page, region))
        if p_curps:
            track.use(f"progenitor_{i}_curp", p_curps[0][1])
        parents.append({
            "nombre": " ".join(x for x in (p_nombres, p_primero, p_segundo) if x) or None,
            "curp": p_curps[0][0] if p_curps else None,
            "nacionalidad": _clean_name(nac),
        })
    while len(parents) < 2:
        parents.append({"nombre": None, "curp": None, "nacionalidad": None})

    data = BirthCertificateData(
        illegible_fields=illegible,
        identificador_electronico=_digits_only(ident_raw),
        curp=curp,
        nombres=nombres,
        primer_apellido=primero,
        segundo_apellido=segundo,
        sexo=sexo,  # type: ignore[arg-type]
        fecha_nacimiento=parse_date(nacimiento_raw) if nacimiento_raw else None,
        lugar_nacimiento=lugar,
        entidad_registro=_clean_name(entidad),
        municipio_registro=_clean_name(municipio),
        oficialia=_digits_only(oficialia),
        fecha_registro=parse_date(registro_raw) if registro_raw else None,
        libro=_digits_only(libro),
        numero_acta=_digits_only(numero_acta),
        progenitor_1_nombre=parents[0]["nombre"],
        progenitor_1_curp=parents[0]["curp"],
        progenitor_1_nacionalidad=parents[0]["nacionalidad"],
        progenitor_2_nombre=parents[1]["nombre"],
        progenitor_2_curp=parents[1]["curp"],
        progenitor_2_nacionalidad=parents[1]["nacionalidad"],
    )
    return data, track.low


# --------------------------------------------------------------------------- acta de defunción

_DECEASED_HEADER = r"PERSONA FALLECIDA|DEL FALLECIDO|DE LA FALLECIDA|DEL FINADO|DEL DIFUNTO"
# Encabezados de las secciones que siguen a la de la persona fallecida (cada una cierra la anterior).
_DEATH_SECTIONS = (r"DATOS DE LA DEFUNCION|DECLARANTE|INFORMANTE|DATOS DE (LOS )?PADRES|FILIACION|^PADRE\b|^MADRE\b|"
                   r"CONYUGE|TESTIGO|ANOTACIONES|\bCERTIFICA\b")


def _section(page: OcrPage, start: str | None, after: float = float("-inf")) -> _Region | None:
    """Región desde el encabezado `start` (o desde arriba) hasta el siguiente encabezado de sección."""
    lines = page.sorted_lines()
    if start is not None:
        regex = re.compile(start)
        head = next((l for l in lines if l.cy > after and regex.search(fold(l.text))), None)
        if head is None:
            return None
        top, first = head.y0, head
    else:
        top, first = float("-inf"), None
    boundary = re.compile(_DEATH_SECTIONS)
    nxt = next((l for l in lines if l is not first and l.y0 > top + 1 and boundary.search(fold(l.text).strip())
                and not (start and re.search(start, fold(l.text)))), None)
    return _Region(y0=top, y1=nxt.y0 if nxt is not None else float("inf"))


def _full_name(page: OcrPage, region: _Region, header: str, track: _Tracker, field: str) -> str | None:
    """Nombre completo de un tercero (cónyuge, declarante): por etiquetas o junto al encabezado."""
    nombres, primero, segundo = _person_name(page, region, track, field)
    if not any((nombres, primero, segundo)):
        full, line = _value_in(page, region, rf"(?:{header})(?:\s*\(?A\)?)?|\bNOMBRE\b")
        track.use(field, line)
        nombres = _clean_name(full)
    return " ".join(x for x in (nombres, primero, segundo) if x) or None


def parse_death_certificate(page: OcrPage, min_confidence: float) -> tuple[DeathCertificateData, list[str]]:
    track = _Tracker(min_confidence)
    illegible: list[str] = []
    everywhere = _Region()

    head = find_label(page, _DECEASED_HEADER)
    deceased = _section(page, _DECEASED_HEADER) or _section(page, None) or everywhere
    # El encabezado del acta (entidad, municipio de registro…) va arriba de la persona fallecida.
    header_zone = _Region(y1=head.y0) if head is not None else deceased

    nombres, primero, segundo = _person_name(page, deceased, track, "nombres")
    if nombres is None and primero is None:
        illegible.append("nombres")
    sexo_raw, sexo_line = _value_in(page, deceased, r"\bSEXO\b", r"HOMBRE|MUJER|MASCULINO|FEMENINO|\b[HMF]\b")
    sexo = {"HOMBRE": "H", "H": "H", "MASCULINO": "H", "MUJER": "M", "M": "M", "F": "M", "FEMENINO": "M"}.get(
        fold(sexo_raw or ""))
    edad, edad_line = _value_in(page, deceased, r"\bEDAD\b", r"\d{1,3}")
    estado_civil, civil_line = _value_in(page, deceased, r"ESTADO CIVIL")
    nacionalidad, nac_line = _value_in(page, deceased, r"NACIONALIDAD")
    nacimiento_raw, born_line = _value_in(page, deceased, r"FECHA DE NACIMIENTO")
    curps = _find_curps(_in_region(page, deceased))
    curp, curp_line = curps[0] if curps else (None, None)

    defuncion_raw, died_line = _value_in(page, everywhere, r"FECHA DE (LA )?DEFUNCION|FECHA DEL? FALLECIMIENTO")
    lugar, lugar_line = _value_in(page, everywhere, r"LUGAR DE (LA )?DEFUNCION|LUGAR DEL? FALLECIMIENTO")
    folio, folio_line = _value_in(page, everywhere, r"(FOLIO|NUMERO) DEL? CERTIFICADO|CERTIFICADO DE DEFUNCION",
                                  r"[0-9OIL]{6,12}")

    entidad, entidad_line = _value_in(page, header_zone, r"ENTIDAD DE REGISTRO|ENTIDAD FEDERATIVA")
    municipio, mun_line = _value_in(page, header_zone, r"MUNICIPIO DE REGISTRO|\bMUNICIPIO\b")
    oficialia, ofi_line = _value_in(page, everywhere, r"OFICIALIA", r"[0-9OIL]{1,5}")
    registro_raw, reg_line = _value_in(page, everywhere, r"FECHA DE REGISTRO")
    libro, libro_line = _value_in(page, everywhere, r"\bLIBRO\b", r"[0-9OIL]{1,6}")
    numero_acta, acta_line = _value_in(page, everywhere, r"(NUMERO DE ACTA|NO\.? DE ACTA|\bACTA\b(?! DE (NACIMIENTO|DEFUNCION)))",
                                       r"[0-9OIL]{1,8}")
    ident_raw, ident_line = _value_in(page, everywhere, r"IDENTIFICADOR ELECTRONICO", r"[0-9OIL ]{8,}")

    for name, line in (("sexo", sexo_line), ("edad", edad_line), ("estado_civil", civil_line),
                       ("nacionalidad", nac_line), ("fecha_nacimiento", born_line), ("curp", curp_line),
                       ("fecha_defuncion", died_line), ("lugar_defuncion", lugar_line),
                       ("folio_certificado_defuncion", folio_line), ("entidad_registro", entidad_line),
                       ("municipio_registro", mun_line), ("oficialia", ofi_line), ("fecha_registro", reg_line),
                       ("libro", libro_line), ("numero_acta", acta_line), ("identificador_electronico", ident_line)):
        track.use(name, line)

    conyuge_zone = _section(page, r"CONYUGE")
    conyuge = _full_name(page, conyuge_zone, r"CONYUGE", track, "conyuge_nombre") if conyuge_zone else None
    declarante_zone = _section(page, r"DECLARANTE|INFORMANTE")
    declarante, parentesco = None, None
    if declarante_zone is not None:
        declarante = _full_name(page, declarante_zone, r"DECLARANTE|INFORMANTE", track, "declarante_nombre")
        parentesco, par_line = _value_in(page, declarante_zone, r"PARENTESCO")
        track.use("declarante_parentesco", par_line)

    data = DeathCertificateData(
        illegible_fields=illegible,
        identificador_electronico=_digits_only(ident_raw),
        curp=curp,
        nombres=nombres,
        primer_apellido=primero,
        segundo_apellido=segundo,
        sexo=sexo,  # type: ignore[arg-type]
        edad=_digits_only(edad),
        estado_civil=_clean_name(estado_civil),
        nacionalidad=_clean_name(nacionalidad),
        fecha_nacimiento=parse_date(nacimiento_raw) if nacimiento_raw else None,
        fecha_defuncion=parse_date(defuncion_raw) if defuncion_raw else None,
        lugar_defuncion=lugar,
        folio_certificado_defuncion=_digits_only(folio),
        entidad_registro=_clean_name(entidad),
        municipio_registro=_clean_name(municipio),
        oficialia=_digits_only(oficialia),
        fecha_registro=parse_date(registro_raw) if registro_raw else None,
        libro=_digits_only(libro),
        numero_acta=_digits_only(numero_acta),
        conyuge_nombre=conyuge,
        declarante_nombre=declarante,
        declarante_parentesco=_clean_name(parentesco),
    )
    return data, track.low


# --------------------------------------------------------------------------- carátula bancaria

_CLABE_CHUNK = re.compile(r"(?:[0-9OQDILSBZG][\s-]?){18,}")
_RFC_CANDIDATE = re.compile(r"\b([A-Z&]{3,4})[\s-]?([0-9OQDILSBZG]{6})[\s-]?([A-Z0-9]{3})\b")
_RFC_LABEL = r"R\.?\s?F\.?\s?C\b"
# El banco también imprime su RFC (persona moral) junto a su razón social.
_BANK_OWN = re.compile(r"S\.?\s?A\.?\b|INSTITUCION|BANCA MULTIPLE|GRUPO FINANCIERO|SOCIEDAD ANONIMA")
_BANK_LABELS = (r"CLABE|INTERBANCARIA|CUENTA|R\.?\s?F\.?\s?C|TITULAR|CLIENTE|NOMBRE|SUCURSAL|SALDO|FECHA|PERIODO|"
                r"MONEDA|PRODUCTO|DOMICILIO|PAGINA|ESTADO DE")
_CREDIT_KEYS = ("TARJETA DE CREDITO", "LIMITE DE CREDITO", "PAGO MINIMO", "PAGO PARA NO GENERAR INTERESES")
_DEBIT_KEYS = ("DEBITO", "CHEQUES", "AHORRO", "NOMINA")


def find_clabe(page: OcrPage) -> tuple[str | None, OcrLine | None, bool]:
    """(CLABE, caja, dígito de control correcto). Prefiere la que cuadra y está junto a la etiqueta "CLABE".

    Corrige O/0, I/1, S/5… solo en tramos con al menos 14 dígitos reales, para no convertir palabras.
    """
    label = find_label(page, r"CLABE")
    near = {id(label), id(value_near(page, label, below=False)), id(value_near(page, label, right=False))} if label else set()
    best: tuple[int, str, OcrLine, bool] | None = None
    for line in page.sorted_lines():
        for chunk in _CLABE_CHUNK.findall(fold(line.text)):
            if sum(c.isdigit() for c in chunk) < 14:
                continue
            digits = re.sub(r"[\s-]", "", chunk).translate(_TO_DIGIT)
            windows = [digits[i:i + 18] for i in range(len(digits) - 17)]
            valid = next((w for w in windows if clabe_check_digit(w[:17]) == int(w[17])), None)
            score = (2 if valid else 0) + (1 if id(line) in near else 0)
            if best is None or score > best[0]:
                best = (score, valid or windows[0], line, valid is not None)
    return (best[1], best[2], best[3]) if best else (None, None, False)


def _find_rfc(page: OcrPage) -> tuple[str | None, OcrLine | None]:
    """El RFC del titular: junto a la etiqueta "RFC" y lejos de la razón social del banco; si no, el de persona física."""
    labels = [l for l in page.sorted_lines() if re.search(_RFC_LABEL, fold(l.text))]
    labeled = {id(l) for l in labels} | {id(value_near(page, l, below=False, exclude=_BANK_LABELS)) for l in labels} \
        | {id(value_near(page, l, right=False, exclude=_BANK_LABELS)) for l in labels}
    best: tuple[int, str, OcrLine] | None = None
    for line in page.sorted_lines():
        text = fold(line.text)
        for m in _RFC_CANDIDATE.finditer(text):
            digits = m[2].translate(_TO_DIGIT)
            if sum(c.isdigit() for c in m[2]) < 4 or not digits.isdigit():
                continue
            rfc = m[1] + digits + m[3]
            score = (3 if id(line) in labeled else 0) + (1 if len(rfc) == 13 else 0) - (4 if _BANK_OWN.search(text) else 0)
            if best is None or score > best[0]:
                best = (score, rfc, line)
    return (best[1], best[2]) if best and best[0] >= 0 else (None, None)


_NOT_A_PERSON = re.compile(r"\bBANCO\b|\bBANK\b|FINANCIER|\bCAJA\b|\bSOFOM\b")
_ADDRESS_HINT = re.compile(r"\d|\bCALLE\b|\bAV\b|AVENIDA|\bCOL\b|COLONIA|\bC\.?P\b|MANZANA|LOTE")


def _unlabeled_holder(page: OcrPage) -> OcrLine | None:
    """Los estados de cuenta imprimen el nombre sin etiqueta, arriba a la izquierda y encima del domicilio."""
    lines = page.sorted_lines()
    aliases = [a for _, names in BANK_CODES.values() for a in names]
    # La razón social del banco ("BANCO X, S.A., INSTITUCIÓN…") repite su nombre: ese no es el titular.
    legal = [fold(l.text) for l in lines if _BANK_OWN.search(fold(l.text))]
    for line in lines:
        text = fold(line.text).strip()
        if line.cy > 0.45 * page.height:
            break
        words = text.split()
        if not (2 <= len(words) <= 6) or not re.fullmatch(r"[A-Z .]+", text) or re.search(_BANK_LABELS, text) \
                or _BANK_OWN.search(text) or any(a in text for a in aliases) or _NOT_A_PERSON.search(text) \
                or any(text in l for l in legal):
            continue
        tol = max(line.height, 1)
        below = [l for l in lines if 0 <= l.y0 - line.y1 < 2.5 * tol and abs(l.x0 - line.x0) < 3 * tol]
        if below and _ADDRESS_HINT.search(fold(below[0].text)) and not _BANK_OWN.search(fold(below[0].text)):
            return line
    return None


def parse_bank_statement(page: OcrPage, min_confidence: float) -> tuple[BankStatementData, list[str]]:
    track = _Tracker(min_confidence)
    illegible: list[str] = []
    text = fold(page.full_text())

    clabe, clabe_line, clabe_ok = find_clabe(page)
    track.use("clabe", clabe_line)
    if clabe_line is not None and not clabe_ok:
        illegible.append("clabe")
    rfc, rfc_line = _find_rfc(page)
    track.use("rfc", rfc_line)

    banco = next((short for _, (short, aliases) in BANK_CODES.items() if any(a in text for a in aliases)), None)
    titular_raw, titular_line = _label_value(
        page, r"NOMBRE DEL (?:CLIENTE|TITULAR)|\bTITULAR\b|\bCLIENTE\b|\bNOMBRE\b", r"[A-Z][A-Z .]{4,}", exclude=_BANK_LABELS)
    titular = _clean_name(titular_raw)
    if titular and len(titular.split()) < 2:
        titular, titular_line = None, None
    if titular is None and (holder := _unlabeled_holder(page)) is not None:
        titular, titular_line = _clean_name(fold(holder.text)), holder
    track.use("titular", titular_line)

    cuenta = None
    for pattern in (r"(?:NUMERO|NUM\.?|NO\.?) DE CUENTA|CUENTA NO\.?", r"\bCUENTA\b(?! CLABE| INTERBANCARIA)"):
        raw, line = _label_value(page, pattern, r"[0-9OIL][0-9OIL \-]{6,20}", exclude=_BANK_LABELS)
        digits = _digits_only(raw)
        if digits and len(digits) >= 7 and digits != clabe:
            cuenta = digits
            track.use("numero_cuenta", line)
            break

    fecha = None
    for pattern in (r"FECHA DE (?:CORTE|EMISION|EXPEDICION|CONSULTA)", r"PERIODO", r"\bFECHA\b"):
        raw, line = _label_value(page, pattern, r".+", exclude=r"CLABE|CUENTA|R\.?\s?F\.?\s?C|TITULAR|SALDO")
        dates = [parse_date(m) for m in re.findall(r"\d{1,2}\s*[/.\- ]\s*(?:\d{2}|[A-Z]{3,10})\s*[/.\- ]\s*\d{4}", raw or "")]
        dates = [d for d in dates if d]
        if dates:
            fecha = dates[-1]  # en un periodo "del … al …", la fecha de corte es la última
            track.use("fecha_documento", line)
            break

    credit = any(k in text for k in _CREDIT_KEYS)
    debit = any(k in text for k in _DEBIT_KEYS)
    tipo = "credito" if credit and not debit else "debito" if debit and not credit else None

    data = BankStatementData(
        illegible_fields=illegible,
        banco=banco,
        titular=titular,
        rfc=rfc,
        clabe=clabe,
        numero_cuenta=cuenta,
        tipo_cuenta=tipo,  # type: ignore[arg-type]
        fecha_documento=fecha,
    )
    return data, track.low


# --------------------------------------------------------------------------- licencia para conducir

_LICENSE_LABELS = (r"LICENCIA|CONDUCIR|CIUDAD DE MEXICO|CDMX|CAPITAL|TRANSFORMACION|GOBIERNO|SECRETARIA|MOVILIDAD|"
                   r"NOMBRE|APELLIDO|CURP|EXPEDICION|EXPEDIDA|ANTIGUEDAD|VIGENCIA|PERMANENTE|\bTIPO\b|FIRMA|"
                   r"FOLIO|NUMERO|\bNO\b|FECHA|NACIONALIDAD|MEXICANA|SANGRE|DESCONOCIDO|ESTADOS UNIDOS|TRANSPORTE")
# La licencia de la CDMX imprime las fechas con año de 2 dígitos ("03/01/26").
_DATE_VALUE = (r"\d{4}\s*[/.\-]\s*\d{2}\s*[/.\-]\s*\d{2}|"
               r"\d{1,2}\s*[/.\- ]\s*(?:\d{2}|[A-Z]{3,10})\s*[/.\- ]\s*\d{4}|"
               r"\d{1,2}\s*[/.\-]\s*\d{1,2}\s*[/.\-]\s*\d{2}\b")


def _license_date(text: str | None, today: date | None = None) -> str | None:
    """Como `parse_date`, más dd/mm/aa: el siglo es el que no deja la fecha en el futuro."""
    if not text:
        return None
    if iso := parse_date(text):
        return iso
    if m := re.search(r"\b(\d{1,2})\s*[/.\-]\s*(\d{1,2})\s*[/.\-]\s*(\d{2})\b", fold(text)):
        today = today or date.today()
        year = 2000 + int(m[3]) if 2000 + int(m[3]) <= today.year else 1900 + int(m[3])
        try:
            return date(year, int(m[2]), int(m[1])).isoformat()
        except ValueError:
            return None
    return None


def _license_number(page: OcrPage, curp: str | None) -> tuple[str | None, OcrLine | None]:
    """Folio: la caja de arriba a la derecha que parece número de licencia; si no, la de la etiqueta FOLIO/No."""
    def as_number(line: OcrLine) -> str | None:
        if _license_date(line.text):  # "03/01/26" también tiene forma de folio
            return None
        compact = re.sub(r"[^A-Z0-9]", "", fold(line.text))
        compact = re.sub(r"^(LICENCIA|FOLIO|NUMERO|NUM|NO)+", "", compact)
        return compact if LICENSE_NUMBER_RE.match(compact) and compact != curp and not CURP_RE.match(compact) else None

    # Diseño 2026: el número va arriba de la etiqueta "Licencia No." (a la derecha, sobre el QR).
    label = find_label(page, r"LICENCIA\s*N[O0]\b|\bFOLIO\b|\bNO\.?\s*DE\s*LICENCIA|\bNUMERO\b")
    if label is not None:
        reach = 2.5 * max(label.height, 1)
        around = [l for l in page.lines if l is not label and abs(l.cy - label.cy) < reach
                  and min(l.x1, label.x1) - max(l.x0, label.x0) > 0]
        for candidate in [label, *sorted(around, key=lambda l: abs(l.cy - label.cy)), value_near(page, label)]:
            if candidate is not None and (number := as_number(candidate)):
                return number, candidate
    top_right = [l for l in page.lines if l.cy < 0.3 * page.height and l.x0 >= 0.4 * page.width and as_number(l)]
    if top_right:
        line = min(top_right, key=lambda l: (l.cy, -l.x1))
        return as_number(line), line
    # Sin etiqueta legible: una caja con la forma exacta del folio de la CDMX (letra + 8 dígitos).
    exact = [l for l in page.sorted_lines() if re.fullmatch(r"[A-Z]\d{8}", re.sub(r"[^A-Z0-9]", "", fold(l.text)))]
    if exact:
        return re.sub(r"[^A-Z0-9]", "", fold(exact[0].text)), exact[0]
    return None, None


def _license_name(page: OcrPage, curp_line: OcrLine | None) -> tuple[str | None, list[OcrLine]]:
    """Nombre completo: hasta 3 renglones solo de letras justo arriba de la CURP (debajo de la foto)."""
    if curp_line is None:
        label = find_label(page, r"^NOMBRE")
        block = lines_between(page, label, None, max_lines=3) if label is not None else []
    else:
        skip = re.compile(_LICENSE_LABELS)
        height = max(curp_line.height, 1)
        center = (curp_line.x0 + curp_line.x1) / 2
        above = sorted(
            (l for l in page.lines if l.cy < curp_line.cy - 0.5 * height and abs((l.x0 + l.x1) / 2 - center) < 0.35 * page.width
             and re.fullmatch(r"[A-Z ]{2,}", fold(l.text).strip()) and not skip.search(fold(l.text))),
            key=lambda l: l.cy, reverse=True,
        )
        # Diseño 2026: la etiqueta "CURP" va en su propio renglón, entre el nombre y la CURP.
        label = next((l for l in page.lines if fold(l.text).strip(" :") == "CURP"
                      and curp_line.y0 - 3 * height < l.cy < curp_line.cy), None)
        block, bottom = [], label.y0 if label is not None else curp_line.y0
        for line in above:  # de abajo hacia arriba, mientras los renglones vayan pegados
            if bottom - line.y1 > 2.5 * height or len(block) == 3:
                break
            block.append(line)
            bottom = line.y0
        block.reverse()
    name = _clean_name(" ".join(l.text for l in block))
    return name, block


def _license_type(page: OcrPage) -> tuple[str | None, OcrLine | None]:
    """'TIPO A' en una caja o la etiqueta TIPO con la letra grande a un lado o debajo."""
    for line in page.sorted_lines():
        if m := re.search(r"\bTIPO\s*:?\s*([A-E]\d?)\b", fold(line.text)):
            return m[1], line
    label = find_label(page, r"^TIPO\b(?!\s*DE\b)")  # no "TIPO DE SANGRE"
    if label is None:
        return None, None
    reach = 4 * max(label.height, 1)
    letters = [l for l in page.lines if l is not label and re.fullmatch(r"[A-E]\d?", fold(l.text).strip())
               and abs(l.cy - label.cy) < reach and l.x1 > label.x0 - reach]
    if not letters:
        return None, None
    best = min(letters, key=lambda l: abs(l.cy - label.cy) + abs(l.x0 - label.x1))
    return fold(best.text).strip(), best


def _antiquity(raw: str | None) -> str | None:
    if not raw:
        return None
    if iso := _license_date(raw):
        return iso
    if m := re.search(r"(\d{1,2})\s*ANOS?", fold(raw)):
        return f"{int(m[1])} AÑOS"
    return raw.strip() or None


def parse_driver_license(page: OcrPage, min_confidence: float,
                         image: "np.ndarray | None" = None) -> tuple[DriverLicenseData, list[str], dict]:
    """Licencia de la CDMX (anverso) por anclas: título, CURP, PERMANENTE, TIPO y la posición del QR.

    `image` es la imagen que leyó el OCR (mismas coordenadas que `page`); sin ella, QR y firma quedan en null.
    """
    track = _Tracker(min_confidence)
    text = fold(page.full_text())

    curps = _find_curps(page.sorted_lines())
    curp, curp_line = curps[0] if curps else (None, None)
    numero, numero_line = _license_number(page, curp)
    nombre, name_lines = _license_name(page, curp_line)
    tipo, tipo_line = _license_type(page)

    expedicion_raw, exp_line = _label_value(page, r"EXPEDICION|EXPEDIDA|EXPEDIDO|FECHA DE EXP", _DATE_VALUE,
                                            exclude=_LICENSE_LABELS)
    antiguedad_raw, ant_line = _label_value(page, r"ANTIGUEDAD", rf"{_DATE_VALUE}|\d{{1,2}}\s*ANOS?",
                                            exclude=_LICENSE_LABELS)
    if "PERMANENTE" in text:
        vigencia, vig_line = "PERMANENTE", find_label(page, r"PERMANENTE")
    else:
        vig_raw, vig_line = _label_value(page, r"VIGENCIA", _DATE_VALUE, exclude=_LICENSE_LABELS)
        vigencia = _license_date(vig_raw)

    for name, lines in (("numero_licencia", [numero_line]), ("nombre_completo", name_lines), ("curp", [curp_line]),
                        ("tipo", [tipo_line]), ("fecha_expedicion", [exp_line]), ("antiguedad", [ant_line]),
                        ("vigencia", [vig_line])):
        track.use(name, *lines)

    tiene_qr = tiene_firma = None
    if image is not None:
        from preprocess import detect_qr, detect_signature  # OpenCV: solo cuando hay imagen

        tiene_qr = detect_qr(image)
        tiene_firma = detect_signature(image, [(l.x0, l.y0, l.x1, l.y1) for l in page.lines])

    data = DriverLicenseData(
        illegible_fields=[],
        documento=DOCUMENT_NAME if re.search(_LICENSE_TITLE, text) else None,
        entidad=CDMX if "CIUDAD DE MEXICO" in text or re.search(r"\bCDMX\b", text) else None,
        numero_licencia=numero,
        tipo=tipo,
        vigencia=vigencia,
        nombre_completo=nombre,
        curp=curp,
        fecha_expedicion=_license_date(expedicion_raw),
        antiguedad=_antiquity(antiguedad_raw),
        tiene_qr=tiene_qr,
        tiene_firma=tiene_firma,
    )
    # Estos datos siempre vienen impresos en la licencia: si no salieron, no se pudieron leer.
    data.illegible_fields = [f for f in ("numero_licencia", "nombre_completo", "curp", "fecha_expedicion", "tipo")
                             if getattr(data, f) is None]
    anchors = {"curp": (curp_line.x0, curp_line.y0, curp_line.x1, curp_line.y1)} if curp_line is not None else {}
    return data, track.low, anchors


# --------------------------------------------------------------------------- entrada


def parse_page(page: OcrPage, min_confidence: float = 0.8, image: "np.ndarray | None" = None,
               hint: DocumentType | None = None) -> ParsedDocument:
    """`image`: la imagen que se le dio al OCR; solo la usa la licencia (QR y firma).

    `hint`: tipo ya conocido por otra lectura (el título de la credencial leído en la foto completa
    con varias credenciales). Solo se usa si este texto, solo, no alcanza para clasificar.
    """
    mrz = find_mrz(page.rows())
    classification = classify(page, mrz)
    if classification.document_type == DocumentType.DESCONOCIDO and hint is not None:
        classification = classification.model_copy(update={
            "document_type": hint, "side": "anverso",
            "reason": "Tipo tomado del título leído en la foto completa (el recorte no lo deja leer)."})
    if classification.document_type == DocumentType.LICENCIA_CONDUCIR:
        data, low, anchors = parse_driver_license(page, min_confidence, image)
        return ParsedDocument(classification, data, low, anchors)
    if classification.document_type == DocumentType.INE:
        data, low = parse_ine(page, classification.side, mrz, min_confidence)
    elif classification.document_type == DocumentType.PASAPORTE:
        data, low = parse_passport(page, mrz, min_confidence)
    elif classification.document_type == DocumentType.ACTA_NACIMIENTO:
        data, low = parse_birth_certificate(page, min_confidence)
    elif classification.document_type == DocumentType.ACTA_DEFUNCION:
        data, low = parse_death_certificate(page, min_confidence)
    elif classification.document_type == DocumentType.CARATULA_BANCARIA:
        data, low = parse_bank_statement(page, min_confidence)
    else:
        return ParsedDocument(classification, None)
    return ParsedDocument(classification, data, low)
