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
from schemas import BirthCertificateData, DocumentClassification, DocumentType, INEData, PassportData
from validators import CURP_RE, curp_check_digit


@dataclass
class ParsedDocument:
    classification: DocumentClassification
    data: INEData | PassportData | BirthCertificateData | None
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
_ACTA_KEYS = ("ACTA DE NACIMIENTO", "REGISTRO CIVIL", "IDENTIFICADOR ELECTRONICO", "DATOS DE FILIACION",
              "PERSONA REGISTRADA")


def classify(page: OcrPage, mrz: MRZResult | None) -> DocumentClassification:
    text = fold(page.full_text())
    ine_score = sum(key in text for key in _INE_KEYS) +(2 if mrz and mrz.format == "TD1" and mrz.issuing_state == "MEX" else 0)
    passport_score = sum(key in text for key in _PASSPORT_KEYS) + (2 if mrz and mrz.format == "TD3" else 0)
    acta_score = sum(key in text for key in _ACTA_KEYS)
    mean_conf = sum(l.confidence for l in page.lines) / len(page.lines) if page.lines else 0.0
    legible = mean_conf >= 0.6 and len(page.lines) >= 5

    if ine_score == 0 and passport_score == 0 and acta_score == 0:
        return DocumentClassification(document_type=DocumentType.DESCONOCIDO, side="no_aplica", is_legible=legible,
                                      reason="No se encontraron textos de INE, pasaporte ni acta de nacimiento.")
    if acta_score > max(ine_score, passport_score):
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
    if m := re.search(r"(\d{1,2})\s*[/.\- ]\s*(\d{2})\s*[/.\- ]\s*(\d{4})", t):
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
                r"REGISTRO CIVIL|ANOTACIONES|CERTIFICA|\bEDAD\b")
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


# --------------------------------------------------------------------------- entrada


def parse_page(page: OcrPage, min_confidence: float = 0.8) -> ParsedDocument:
    mrz = find_mrz(page.rows())
    classification = classify(page, mrz)
    if classification.document_type == DocumentType.INE:
        data, low = parse_ine(page, classification.side, mrz, min_confidence)
    elif classification.document_type == DocumentType.PASAPORTE:
        data, low = parse_passport(page, mrz, min_confidence)
    elif classification.document_type == DocumentType.ACTA_NACIMIENTO:
        data, low = parse_birth_certificate(page, min_confidence)
    else:
        return ParsedDocument(classification, None)
    return ParsedDocument(classification, data, low)
