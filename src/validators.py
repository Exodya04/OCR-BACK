"""Validación determinista de lo que extrajo el modelo.

Nada aquí llama a la API: son reglas fijas (formatos, dígitos verificadores, fechas,
coherencia MRZ ↔ zona visual). Cada regla devuelve `ValidationIssue`; el servicio decide
qué hacer con ellas (rechazar, pedir revisión humana, etc.).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import date
from typing import Literal

from schemas import INEData, PassportData

Severity = Literal["error", "warning"]


@dataclass(frozen=True)
class ValidationIssue:
    field: str
    code: str
    message: str
    severity: Severity = "error"

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


# --------------------------------------------------------------------------- utilidades


def parse_iso_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _check_iso_date(field: str, value: str | None) -> list[ValidationIssue]:
    if value is not None and parse_iso_date(value) is None:
        return [ValidationIssue(field, "fecha_invalida", f"'{value}' no es una fecha YYYY-MM-DD válida.")]
    return []


# --------------------------------------------------------------------------- CURP

CURP_RE = re.compile(r"^[A-Z][AEIOUX][A-Z]{2}\d{2}(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])[HMX][A-Z]{2}[B-DF-HJ-NP-TV-Z]{3}[A-Z\d]\d$")
_CURP_ALPHABET = "0123456789ABCDEFGHIJKLMNÑOPQRSTUVWXYZ"


def curp_check_digit(curp17: str) -> int:
    """Dígito verificador oficial de la CURP sobre sus primeros 17 caracteres."""
    total = sum(_CURP_ALPHABET.index(char) * (18 - i) for i, char in enumerate(curp17))
    return (10 - total % 10) % 10


def validate_curp(curp: str | None, field: str = "curp") -> list[ValidationIssue]:
    if curp is None:
        return []
    if not CURP_RE.match(curp):
        return [ValidationIssue(field, "curp_formato", f"'{curp}' no cumple el formato de CURP.")]
    if curp_check_digit(curp[:17]) != int(curp[17]):
        return [ValidationIssue(field, "curp_digito", "El dígito verificador de la CURP no coincide.")]
    return []


# --------------------------------------------------------------------------- MRZ (ICAO 9303)

_MRZ_WEIGHTS = (7, 3, 1)


def mrz_char_value(char: str) -> int:
    if char.isdigit():
        return int(char)
    if "A" <= char <= "Z":
        return ord(char) - ord("A") + 10
    if char == "<":
        return 0
    raise ValueError(f"Carácter MRZ inválido: {char!r}")


def mrz_check_digit(data: str) -> int:
    return sum(mrz_char_value(c) * _MRZ_WEIGHTS[i % 3] for i, c in enumerate(data)) % 10


def _mrz_yymmdd_to_date(yymmdd: str, *, future: bool) -> date | None:
    """Convierte AAMMDD a fecha. Nacimiento → siglo pasado si cae en el futuro; caducidad → 20xx."""
    try:
        yy, mm, dd = int(yymmdd[0:2]), int(yymmdd[2:4]), int(yymmdd[4:6])
        year = 2000 + yy
        if not future and date(year, mm, dd) > date.today():
            year -= 100
        return date(year, mm, dd)
    except ValueError:
        return None


def validate_td3_line2(line2: str | None) -> list[ValidationIssue]:
    """Valida los dígitos verificadores de la línea 2 de un pasaporte TD3 (44 caracteres)."""
    if line2 is None:
        return []
    if len(line2) != 44 or not re.fullmatch(r"[A-Z0-9<]{44}", line2):
        return [ValidationIssue("mrz_linea_2", "mrz_formato", "La línea 2 de la MRZ debe tener 44 caracteres [A-Z0-9<].")]

    checks = {
        "numero_pasaporte": (line2[0:9], line2[9]),
        "fecha_nacimiento": (line2[13:19], line2[19]),
        "fecha_caducidad": (line2[21:27], line2[27]),
    }
    issues = [
        ValidationIssue("mrz_linea_2", f"mrz_digito_{name}", f"Dígito verificador MRZ inválido para {name}.")
        for name, (data, digit) in checks.items()
        if not digit.isdigit() or mrz_check_digit(data) != int(digit)
    ]
    # Número personal: el dígito puede ser '<' si el campo está vacío.
    personal, personal_digit = line2[28:42], line2[42]
    if not (personal_digit == "<" and set(personal) == {"<"}):
        if not personal_digit.isdigit() or mrz_check_digit(personal) != int(personal_digit):
            issues.append(ValidationIssue("mrz_linea_2", "mrz_digito_personal", "Dígito verificador MRZ inválido para el número personal."))
    composite = line2[0:10] + line2[13:20] + line2[21:43]
    if not line2[43].isdigit() or mrz_check_digit(composite) != int(line2[43]):
        issues.append(ValidationIssue("mrz_linea_2", "mrz_digito_compuesto", "Dígito verificador compuesto de la MRZ inválido."))
    return issues


# --------------------------------------------------------------------------- por documento


def validate_ine(data: INEData, today: date | None = None) -> list[ValidationIssue]:
    today = today or date.today()
    issues: list[ValidationIssue] = []
    issues += _check_iso_date("fecha_nacimiento", data.fecha_nacimiento)
    issues += validate_curp(data.curp)

    if data.clave_elector is not None and not re.fullmatch(r"[A-Z]{6}\d{8}[HMX]\d{3}", data.clave_elector):
        issues.append(ValidationIssue("clave_elector", "clave_elector_formato", "La clave de elector no cumple el formato de 18 caracteres."))

    if data.seccion is not None and not re.fullmatch(r"\d{4}", data.seccion):
        issues.append(ValidationIssue("seccion", "seccion_formato", "La sección electoral debe tener 4 dígitos."))

    # Vigencia: se toma el último año que aparezca ('2023 - 2033' → 2033).
    if data.vigencia is not None:
        years = re.findall(r"\d{4}", data.vigencia)
        if not years:
            issues.append(ValidationIssue("vigencia", "vigencia_formato", f"No se encontró un año en '{data.vigencia}'."))
        elif int(years[-1]) < today.year:
            issues.append(ValidationIssue("vigencia", "documento_vencido", f"La credencial venció en {years[-1]}."))

    # Coherencia CURP ↔ fecha de nacimiento y sexo.
    birth = parse_iso_date(data.fecha_nacimiento)
    if data.curp and CURP_RE.match(data.curp):
        if birth and data.curp[4:10] != birth.strftime("%y%m%d"):
            issues.append(ValidationIssue("curp", "curp_vs_fecha_nacimiento", "La fecha en la CURP no coincide con la fecha de nacimiento.", "warning"))
        if data.sexo and data.curp[10] != data.sexo:
            issues.append(ValidationIssue("curp", "curp_vs_sexo", "El sexo en la CURP no coincide con el impreso.", "warning"))
    return issues


def validate_passport(data: PassportData, today: date | None = None) -> list[ValidationIssue]:
    today = today or date.today()
    issues: list[ValidationIssue] = []
    for field in ("fecha_nacimiento", "fecha_expedicion", "fecha_caducidad"):
        issues += _check_iso_date(field, getattr(data, field))

    expiry = parse_iso_date(data.fecha_caducidad)
    if expiry and expiry < today:
        issues.append(ValidationIssue("fecha_caducidad", "documento_vencido", f"El pasaporte caducó el {expiry.isoformat()}."))

    if data.mrz_linea_1 is not None and (len(data.mrz_linea_1) != 44 or not data.mrz_linea_1.startswith("P")):
        issues.append(ValidationIssue("mrz_linea_1", "mrz_formato", "La línea 1 de la MRZ debe tener 44 caracteres y empezar con 'P'."))

    line2_issues = validate_td3_line2(data.mrz_linea_2)
    issues += line2_issues

    # Coherencia MRZ ↔ zona visual (solo si la línea 2 tiene formato válido).
    line2 = data.mrz_linea_2
    if line2 and not any(i.code == "mrz_formato" for i in line2_issues):
        mrz_number = line2[0:9].rstrip("<")
        if data.numero_pasaporte and mrz_number != data.numero_pasaporte.replace(" ", ""):
            issues.append(ValidationIssue("numero_pasaporte", "mrz_vs_visual", "El número de pasaporte no coincide con la MRZ."))
        mrz_birth = _mrz_yymmdd_to_date(line2[13:19], future=False)
        if mrz_birth and parse_iso_date(data.fecha_nacimiento) not in (None, mrz_birth):
            issues.append(ValidationIssue("fecha_nacimiento", "mrz_vs_visual", "La fecha de nacimiento no coincide con la MRZ."))
        mrz_expiry = _mrz_yymmdd_to_date(line2[21:27], future=True)
        if mrz_expiry and expiry not in (None, mrz_expiry):
            issues.append(ValidationIssue("fecha_caducidad", "mrz_vs_visual", "La fecha de caducidad no coincide con la MRZ."))
        if data.sexo and line2[20] not in ("<", data.sexo):
            issues.append(ValidationIssue("sexo", "mrz_vs_visual", "El sexo no coincide con la MRZ.", "warning"))
    return issues
