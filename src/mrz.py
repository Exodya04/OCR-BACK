"""Lectura de la zona MRZ (ICAO 9303) a partir de texto de OCR, con autocorrección.

- TD3: pasaportes, 2 líneas de 44 caracteres.
- TD1: tarjetas (reverso de la INE), 3 líneas de 30 caracteres.

El OCR confunde caracteres parecidos (O/0, I/1, S/5, B/8...). Como cada campo de la MRZ
tiene un tipo conocido (numérico o alfabético) y un dígito verificador, se corrige por
posición y se prueba con el dígito verificador cuál es la lectura correcta.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass
from datetime import date

from validators import mrz_check_digit

# Caracteres que el OCR suele confundir, en ambos sentidos.
_TO_DIGIT = str.maketrans({"O": "0", "Q": "0", "D": "0", "U": "0", "I": "1", "L": "1", "T": "1",
                           "Z": "2", "S": "5", "B": "8", "G": "6"})
_TO_ALPHA = str.maketrans({"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B", "6": "G"})
_AMBIGUOUS = {"0": "O", "O": "0", "1": "I", "I": "1", "5": "S", "S": "5", "8": "B", "B": "8",
              "2": "Z", "Z": "2", "6": "G", "G": "6"}


def normalize_mrz_text(text: str) -> str:
    """Mayúsculas, sin espacios y con los rellenos que el OCR suele confundir convertidos a '<'."""
    text = text.upper().replace(" ", "")
    # Signos que el OCR pone en lugar de un '<' del relleno. Se convierten, no se borran: borrar
    # uno recorre la línea y deja los dígitos de control fuera de su posición.
    text = re.sub(r"[«‹<\[\]{}()*^~+=]", "<", text)
    text = re.sub(r"[^A-Z0-9<]", "", text)
    # Una 'K' entre dos '<' casi siempre es otro '<' mal leído.
    return re.sub(r"(?<=<)K(?=<)", "<", re.sub(r"(?<=<)K(?=<)", "<", text))


def _fit(line: str, length: int) -> str:
    """Ajusta la longitud: rellena con '<' o recorta los '<' sobrantes del final."""
    if len(line) < length:
        return line + "<" * (length - len(line))
    return line[:length]


def _digits(value: str) -> str:
    return value.translate(_TO_DIGIT)


def _alpha(value: str) -> str:
    return value.translate(_TO_ALPHA)


def _repair(value: str, check: str, *, numeric: bool = False, max_changes: int = 2) -> tuple[str, bool]:
    """Devuelve `value` corregido para que cuadre con `check`, o el original si no se logra.

    `numeric=True` (fechas): solo se convierten letras a dígitos; no se prueban sustituciones.
    """
    check = _digits(check)
    if numeric:
        value = _digits(value)
    if not check.isdigit() or not re.fullmatch(r"[A-Z0-9<]+", value):
        return value, False
    if mrz_check_digit(value) == int(check):
        return value, True
    if numeric:
        return value, False
    positions = [i for i, c in enumerate(value) if c in _AMBIGUOUS]
    for n in range(1, max_changes + 1):
        for combo in itertools.combinations(positions, n):
            candidate = list(value)
            for i in combo:
                candidate[i] = _AMBIGUOUS[candidate[i]]
            joined = "".join(candidate)
            if mrz_check_digit(joined) == int(check):
                return joined, True
    return value, False


def _names(field: str) -> tuple[str, str]:
    """'PEREZ<LOPEZ<<JUAN<CARLOS' → ('PEREZ LOPEZ', 'JUAN CARLOS')."""
    field = _alpha(field).rstrip("<")
    surname, _, given = field.partition("<<")
    clean = lambda s: re.sub(r"<+", " ", s).strip()  # noqa: E731
    return clean(surname), clean(given)


def yymmdd_to_iso(value: str, *, future: bool) -> str | None:
    """AAMMDD → YYYY-MM-DD. Nacimiento: siglo pasado si cae en el futuro. Caducidad: 20xx."""
    if not re.fullmatch(r"\d{6}", value):
        return None
    yy, mm, dd = int(value[:2]), int(value[2:4]), int(value[4:6])
    year = 2000 + yy
    try:
        if not future and date(year, mm, dd) > date.today():
            year -= 100
        return date(year, mm, dd).isoformat()
    except ValueError:
        return None


@dataclass
class MRZResult:
    format: str                    # "TD1" | "TD3"
    lines: list[str]
    document_code: str
    issuing_state: str
    document_number: str
    surnames: str
    given_names: str
    nationality: str
    birth_date: str | None         # YYYY-MM-DD
    sex: str | None
    expiry_date: str | None        # YYYY-MM-DD
    checks_ok: bool                # todos los dígitos verificadores cuadran (tras la corrección)


def parse_td3(line1: str, line2: str) -> MRZResult:
    line1, line2 = _fit(normalize_mrz_text(line1), 44), _fit(normalize_mrz_text(line2), 44)
    number, ok_number = _repair(line2[0:9], line2[9])
    birth, ok_birth = _repair(line2[13:19], line2[19], numeric=True)
    expiry, ok_expiry = _repair(line2[21:27], line2[27], numeric=True)
    personal = line2[28:42]
    line2 = (number + _digits(line2[9]) + _alpha(line2[10:13]) + birth + _digits(line2[19])
             + line2[20] + expiry + _digits(line2[27]) + personal + line2[42] + _digits(line2[43]))
    composite = line2[0:10] + line2[13:20] + line2[21:43]
    ok_composite = line2[43].isdigit() and mrz_check_digit(composite) == int(line2[43])
    surnames, given = _names(line1[5:44])
    sex = {"M": "M", "F": "F"}.get(line2[20], "X" if line2[20] in "<X" else None)
    return MRZResult(
        format="TD3", lines=[line1, line2], document_code=line1[0:2].rstrip("<"),
        issuing_state=_alpha(line1[2:5]).replace("<", ""), document_number=number.rstrip("<"),
        surnames=surnames, given_names=given, nationality=_alpha(line2[10:13]).replace("<", ""),
        birth_date=yymmdd_to_iso(birth, future=False), sex=sex,
        expiry_date=yymmdd_to_iso(expiry, future=True),
        checks_ok=ok_number and ok_birth and ok_expiry and ok_composite,
    )


def parse_td1(line1: str, line2: str, line3: str) -> MRZResult:
    line1, line2, line3 = (_fit(normalize_mrz_text(x), 30) for x in (line1, line2, line3))
    number, ok_number = _repair(line1[5:14], line1[14])
    birth, ok_birth = _repair(line2[0:6], line2[6], numeric=True)
    expiry, ok_expiry = _repair(line2[8:14], line2[14], numeric=True)
    line1 = line1[0:5] + number + _digits(line1[14]) + line1[15:30]
    line2 = birth + _digits(line2[6]) + line2[7] + expiry + _digits(line2[14]) + _alpha(line2[15:18]) + line2[18:29] + _digits(line2[29])
    composite = line1[5:30] + line2[0:7] + line2[8:15] + line2[18:29]
    ok_composite = line2[29].isdigit() and mrz_check_digit(composite) == int(line2[29])
    surnames, given = _names(line3)
    sex = {"M": "M", "F": "F", "H": "H"}.get(line2[7], "X" if line2[7] in "<X" else None)
    return MRZResult(
        format="TD1", lines=[line1, line2, line3], document_code=line1[0:2].rstrip("<"),
        issuing_state=_alpha(line1[2:5]).replace("<", ""), document_number=number.rstrip("<"),
        surnames=surnames, given_names=given, nationality=_alpha(line2[15:18]).replace("<", ""),
        birth_date=yymmdd_to_iso(birth, future=False), sex=sex,
        expiry_date=yymmdd_to_iso(expiry, future=True),
        checks_ok=ok_number and ok_birth and ok_expiry and ok_composite,
    )


def _looks_like_mrz(text: str) -> bool:
    return text.count("<") >= 2 and len(text) >= 20


def _split_merged_td3(text: str) -> MRZResult:
    """Separa un TD3 fundido: se prueba dónde empieza el renglón 2 y gana el corte cuyos
    dígitos de control cuadran (una MRZ de verdad se valida a sí misma)."""
    cuts = sorted(range(max(32, len(text) - 48), min(49, len(text) - 39)), key=lambda c: abs(c - 44))
    results = [parse_td3(text[:cut], text[cut:]) for cut in cuts]
    return next((r for r in results if r.checks_ok), results[0])


def find_mrz(lines: list[str]) -> MRZResult | None:
    """Busca una MRZ TD3 o TD1 entre las líneas de texto (ya ordenadas de arriba a abajo)."""
    normalized = [n for n in (normalize_mrz_text(t) for t in lines) if n]
    candidates = [n for n in normalized if _looks_like_mrz(n)]
    # TD3: una línea que empieza con P y la siguiente de ~44. Se toma cada renglón del OCR
    # como un renglón de la MRZ (en vez de concatenar y cortar a 44): así, si el OCR se
    # come un '<' del relleno, el renglón 2 no se recorre ni se pierde. El renglón 2 puede
    # no traer ningún '<' (pasaportes mexicanos: la CURP llena el número personal).
    for i in range(len(normalized) - 1):
        first, second = normalized[i], normalized[i + 1]
        if (first.startswith("P") and _looks_like_mrz(first) and 36 <= len(first) <= 48
                and 40 <= len(second) <= 48 and re.match(r"^[A-Z0-9<]{9}\d", second)):
            return parse_td3(first, second)
    # TD3 con los dos renglones fundidos en uno solo (pasa con fotos inclinadas).
    for text in candidates:
        if text.startswith("P") and 80 <= len(text) <= 92:
            return _split_merged_td3(text)
    # TD1: tres líneas de ~30.
    for i in range(len(candidates) - 2):
        trio = candidates[i:i + 3]
        if all(26 <= len(x) <= 34 for x in trio) and trio[0][0] in "IAC":
            return parse_td1(*trio)
    return None
