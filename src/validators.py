"""Validación determinista de lo que extrajo el modelo.

Nada aquí llama a la API: son reglas fijas (formatos, dígitos verificadores, fechas,
coherencia MRZ ↔ zona visual). Cada regla devuelve `ValidationIssue`; el servicio decide
qué hacer con ellas (rechazar, pedir revisión humana, etc.).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass
from datetime import date
from typing import Literal

from schemas import BankStatementData, BirthCertificateData, DeathCertificateData, DriverLicenseData, INEData, PassportData
from schemas.driver_license import CDMX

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


# Partículas que la CURP omite en apellidos y nombres compuestos ("DE LA CRUZ" → CRUZ).
_CURP_PARTICLES = {"DA", "DAS", "DE", "DEL", "DER", "DI", "DIE", "DD", "EL", "LA", "LOS", "LAS", "LE", "LES",
                   "MAC", "MC", "VAN", "VON", "Y"}
# Nombres de pila tan comunes que la CURP usa el segundo nombre ("MARIA GUADALUPE" → G).
_CURP_SKIPPED_NAMES = {"MARIA", "MA", "M", "JOSE", "J"}


def _curp_words(text: str | None) -> list[str]:
    if not text:
        return []
    text = text.upper().replace("Ñ", "X")  # la Ñ se escribe X en la CURP
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    return re.sub(r"[^A-Z ]", " ", text).split()


def _first_meaningful(words: list[str], skip: set[str]) -> str | None:
    for word in words:
        if word not in skip:
            return word
    return words[-1] if words else None


def curp_name_letters(primer_apellido: str | None, segundo_apellido: str | None, nombres: str | None) -> str | None:
    """Las 4 letras iniciales que la CURP debería tener según el nombre (reglas del RENAPO)."""
    paterno = _first_meaningful(_curp_words(primer_apellido), _CURP_PARTICLES)
    materno = _first_meaningful(_curp_words(segundo_apellido), _CURP_PARTICLES)
    words = [w for w in _curp_words(nombres) if w not in _CURP_PARTICLES]
    nombre = words[1] if len(words) > 1 and words[0] in _CURP_SKIPPED_NAMES else (words[0] if words else None)
    if not paterno or not nombre:
        return None
    vowel = next((c for c in paterno[1:] if c in "AEIOU"), "X")
    return paterno[0] + vowel + (materno[0] if materno else "X") + nombre[0]


def check_curp_vs_person(
    curp: str | None, *, fecha_nacimiento: str | None, sexo_hm: str | None,
    primer_apellido: str | None = None, segundo_apellido: str | None = None, nombres: str | None = None,
    field: str = "curp",
) -> list[ValidationIssue]:
    """Coherencia de una CURP válida con los demás datos impresos. Solo advertencias: la CURP
    puede tener excepciones (palabras altisonantes, homonimias) que no se pueden deducir."""
    if not curp or not CURP_RE.match(curp):
        return []
    issues: list[ValidationIssue] = []
    birth = parse_iso_date(fecha_nacimiento)
    if birth and curp[4:10] != birth.strftime("%y%m%d"):
        issues.append(ValidationIssue(field, "curp_vs_fecha_nacimiento", "La fecha en la CURP no coincide con la fecha de nacimiento.", "warning"))
    if sexo_hm and curp[10] in "HM" and curp[10] != sexo_hm:
        issues.append(ValidationIssue(field, "curp_vs_sexo", "El sexo en la CURP no coincide con el impreso.", "warning"))
    expected = curp_name_letters(primer_apellido, segundo_apellido, nombres)
    # La 2.ª letra se cambia por X cuando las 4 forman una palabra inconveniente.
    if expected and not (curp[:4] == expected or (curp[1] == "X" and curp[0] + curp[2:4] == expected[0] + expected[2:])):
        issues.append(ValidationIssue(field, "curp_vs_nombre", f"Las iniciales de la CURP ({curp[:4]}) no corresponden al nombre ({expected}).", "warning"))
    return issues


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


# Transliteración ICAO 9303: la MRZ no admite acentos y algunas letras se escriben con dos.
_ICAO_TRANSLIT = str.maketrans({"Ä": "AE", "Ö": "OE", "Ü": "UE", "ß": "SS", "Æ": "AE", "Ø": "OE", "Å": "AA"})


def _mrz_name_variants(text: str | None) -> set[str]:
    """Formas comparables de un nombre impreso contra la MRZ: guiones, apóstrofos y acentos
    se vuelven separadores o se quitan ('PÉREZ-GARCÍA' → 'PEREZ GARCIA'); con y sin la
    transliteración alemana ('MÜLLER' → 'MULLER' y 'MUELLER')."""
    if not text:
        return set()
    variants = set()
    for candidate in (text.upper(), text.upper().translate(_ICAO_TRANSLIT)):
        plain = "".join(c for c in unicodedata.normalize("NFKD", candidate) if not unicodedata.combining(c))
        plain = re.sub(r"['’`]", "", plain)
        variants.add(" ".join(re.sub(r"[^A-Z]", " ", plain).split()))
    return variants


def _mrz_names(line1: str) -> tuple[str, str]:
    surnames, _, given = line1[5:].partition("<<")
    clean = lambda s: " ".join(s.replace("<", " ").split())  # noqa: E731
    return clean(surnames), clean(given)


def _filler_misread(field: str, surnames: str | None, given: str | None) -> bool:
    """¿El campo de nombre de la MRZ es el impreso salvo un '<' que el OCR leyó como letra?

    Caso real: '...APELLIDO<<NOMBRE' leído como '...APELLIDOS<NOMBRE'. El nombre de la MRZ no
    tiene dígito de control, así que solo se perdona esa diferencia: una, y en un relleno.
    """
    if not surnames or not given:
        return False
    for s in _mrz_name_variants(surnames):
        for g in _mrz_name_variants(given):
            expected = (s.replace(" ", "<") + "<<" + g.replace(" ", "<")).ljust(len(field), "<")[:len(field)]
            diffs = [i for i, (a, b) in enumerate(zip(expected, field)) if a != b]
            if len(diffs) == 1 and expected[diffs[0]] == "<":
                return True
    return False


def _names_match(printed: str | None, mrz_value: str, *, truncated: bool) -> bool | None:
    """True/False si se pudo comparar; None si falta alguno de los dos."""
    if not printed or not mrz_value:
        return None
    variants = _mrz_name_variants(printed)
    return mrz_value in variants or (truncated and any(v.startswith(mrz_value) for v in variants))


# Gentilicios frecuentes → código ICAO. Lo que no esté aquí ni sea un código de 3 letras no se compara.
_NATIONALITY_CODES = {
    "MEX": ("MEXICANA", "MEXICANO", "MEXICAN", "MEXICO"),
    "USA": ("ESTADOUNIDENSE", "AMERICAN", "AMERICANA", "UNITED STATES OF AMERICA", "UNITED STATES"),
    "CAN": ("CANADIENSE", "CANADIAN"),
    "ESP": ("ESPANOLA", "ESPANOL", "SPANISH"),
    "COL": ("COLOMBIANA", "COLOMBIANO", "COLOMBIAN"),
    "GTM": ("GUATEMALTECA", "GUATEMALTECO", "GUATEMALAN"),
    "ARG": ("ARGENTINA", "ARGENTINO", "ARGENTINE"),
    "BRA": ("BRASILENA", "BRASILENO", "BRAZILIAN"),
    "VEN": ("VENEZOLANA", "VENEZOLANO", "VENEZUELAN"),
    "CUB": ("CUBANA", "CUBANO", "CUBAN"),
    "CHN": ("CHINA", "CHINO", "CHINESE"),
    "FRA": ("FRANCESA", "FRANCES", "FRENCH"),
    "D": ("ALEMANA", "ALEMAN", "GERMAN", "DEUTSCH", "DEU"),
}


def nationality_code(printed: str | None) -> str | None:
    if not printed:
        return None
    plain = "".join(c for c in unicodedata.normalize("NFKD", printed.upper()) if not unicodedata.combining(c))
    for part in re.split(r"[/,]", plain):  # 'MEXICANA/MEXICAN'
        part = " ".join(re.sub(r"[^A-Z ]", " ", part).split())
        for code, names in _NATIONALITY_CODES.items():
            if part == code or part in names:
                return code
        if re.fullmatch(r"[A-Z]{3}", part):
            return part
    return None


def _same_country(a: str, b: str) -> bool:
    """Igualdad con las dos excepciones de la norma: Alemania es 'D' en la MRZ y el Reino
    Unido tiene varios códigos de nacionalidad (GBR, GBD, GBN...)."""
    a, b = a.replace("<", ""), b.replace("<", "")
    return a == b or {a, b} <= {"D", "DEU"} or (a[:2] == b[:2] == "GB")


def validate_passport(data: PassportData, today: date | None = None) -> list[ValidationIssue]:
    today = today or date.today()
    issues: list[ValidationIssue] = []
    for field in ("fecha_nacimiento", "fecha_expedicion", "fecha_caducidad"):
        issues += _check_iso_date(field, getattr(data, field))

    birth = parse_iso_date(data.fecha_nacimiento)
    issued = parse_iso_date(data.fecha_expedicion)
    expiry = parse_iso_date(data.fecha_caducidad)
    if expiry and expiry < today:
        issues.append(ValidationIssue("fecha_caducidad", "documento_vencido", f"El pasaporte caducó el {expiry.isoformat()}."))
    if issued and expiry and issued >= expiry:
        issues.append(ValidationIssue("fecha_expedicion", "fechas_incoherentes", "La fecha de expedición no es anterior a la de caducidad.", "warning"))
    if birth and issued and birth > issued:
        issues.append(ValidationIssue("fecha_nacimiento", "fechas_incoherentes", "La fecha de nacimiento es posterior a la de expedición.", "warning"))

    # CURP (pasaportes mexicanos): formato, dígito y coherencia con la persona.
    sexo_hm = {"M": "H", "F": "M"}.get(data.sexo or "")
    issues += validate_curp(data.curp)
    issues += check_curp_vs_person(data.curp, fecha_nacimiento=data.fecha_nacimiento, sexo_hm=sexo_hm)

    line1, line2 = data.mrz_linea_1, data.mrz_linea_2
    if line1 is None and line2 is None:
        issues.append(ValidationIssue(
            "mrz", "mrz_ausente",
            "No se encontró la zona de lectura mecánica (MRZ); los datos no se contrastaron contra ella.", "warning",
        ))
        return issues
    line1_ok = line1 is not None and len(line1) == 44 and line1.startswith("P")
    line2_issues = validate_td3_line2(line2)
    if not line1_ok or line2 is None or line2_issues:
        # Una MRZ mal leída no es una identidad inconsistente: se avisa y no se compara contra
        # ella, porque compararía datos buenos contra una lectura dañada.
        motivos = sorted({i.code.removeprefix("mrz_digito_") for i in line2_issues} | ({"linea_1"} if not line1_ok else set()))
        issues.append(ValidationIssue(
            "mrz", "mrz_no_verificable",
            f"No se pudo verificar la MRZ ({', '.join(motivos) or 'incompleta'}); los datos no se contrastaron contra ella.",
            "warning",
        ))
        return issues

    # Coherencia MRZ ↔ hoja de datos (solo con una MRZ íntegra).
    mrz_number = line2[0:9].rstrip("<")
    if data.numero_pasaporte and mrz_number != re.sub(r"[\s-]", "", data.numero_pasaporte.upper()):
        issues.append(ValidationIssue("numero_pasaporte", "mrz_vs_visual", "El número de pasaporte no coincide con la MRZ."))
    mrz_birth = _mrz_yymmdd_to_date(line2[13:19], future=False)
    if mrz_birth and birth not in (None, mrz_birth):
        issues.append(ValidationIssue("fecha_nacimiento", "mrz_vs_visual", "La fecha de nacimiento no coincide con la MRZ."))
    mrz_expiry = _mrz_yymmdd_to_date(line2[21:27], future=True)
    if mrz_expiry and expiry not in (None, mrz_expiry):
        issues.append(ValidationIssue("fecha_caducidad", "mrz_vs_visual", "La fecha de caducidad no coincide con la MRZ."))
    if data.sexo and line2[20] not in ("<", data.sexo):
        issues.append(ValidationIssue("sexo", "mrz_vs_visual", "El sexo no coincide con la MRZ.", "warning"))

    truncated = line1[43] != "<"  # sin relleno al final: el nombre no cupo y se abrevió
    mrz_surnames, mrz_given = _mrz_names(line1)
    if truncated and "<<" not in line1[5:]:
        # Nombre largo truncado sin el '<<' que separa apellidos de nombres (la abreviación o el OCR
        # se lo comió): la MRZ solo trae "APELLIDOS NOMBRE...", así que se compara el nombre completo.
        full = " ".join(part for part in (data.apellidos, data.nombres) if part)
        if _names_match(full, mrz_surnames, truncated=True) is False \
                and not _filler_misread(line1[5:44], data.apellidos, data.nombres):
            issues.append(ValidationIssue("apellidos", "mrz_vs_visual",
                                          f"El nombre no coincide con la MRZ ('{mrz_surnames}').", "warning"))
        mrz_surnames = mrz_given = ""   # ya comparado: no repetir por campo
    for field, printed, mrz_value in (("apellidos", data.apellidos, mrz_surnames), ("nombres", data.nombres, mrz_given)):
        if _names_match(printed, mrz_value, truncated=truncated) is False:
            issues.append(ValidationIssue(field, "mrz_vs_visual", f"No coincide con la MRZ ('{mrz_value}').", "warning"))

    code = nationality_code(data.nacionalidad)
    mrz_nat = line2[10:13]
    if code and mrz_nat.strip("<") and not _same_country(code, mrz_nat):
        issues.append(ValidationIssue("nacionalidad", "mrz_vs_visual", f"La nacionalidad no coincide con la MRZ ({mrz_nat.strip('<')}).", "warning"))

    # México pone la CURP en el número personal (14 posiciones: puede venir recortada).
    personal = line2[28:42].strip("<")
    if data.curp and personal and len(personal) >= 10 and not (data.curp.startswith(personal) or personal.startswith(data.curp)):
        issues.append(ValidationIssue("curp", "mrz_vs_visual", "La CURP no corresponde al número personal de la MRZ.", "warning"))
    return issues


def validate_birth_certificate(data: BirthCertificateData, today: date | None = None) -> list[ValidationIssue]:
    today = today or date.today()
    issues: list[ValidationIssue] = []
    for field in ("fecha_nacimiento", "fecha_registro"):
        issues += _check_iso_date(field, getattr(data, field))

    birth = parse_iso_date(data.fecha_nacimiento)
    registered = parse_iso_date(data.fecha_registro)
    if birth and birth > today:
        issues.append(ValidationIssue("fecha_nacimiento", "fecha_futura", "La fecha de nacimiento está en el futuro."))
    if birth and registered and registered < birth:
        issues.append(ValidationIssue("fecha_registro", "fechas_incoherentes", "La fecha de registro es anterior al nacimiento."))
    if registered and registered > today:
        issues.append(ValidationIssue("fecha_registro", "fecha_futura", "La fecha de registro está en el futuro."))

    if data.identificador_electronico is not None and not data.identificador_electronico.isdigit():
        issues.append(ValidationIssue("identificador_electronico", "identificador_formato", "El identificador electrónico debe tener solo dígitos.", "warning"))

    issues += validate_curp(data.curp)
    issues += check_curp_vs_person(
        data.curp, fecha_nacimiento=data.fecha_nacimiento, sexo_hm=data.sexo,
        primer_apellido=data.primer_apellido, segundo_apellido=data.segundo_apellido, nombres=data.nombres,
    )
    for field in ("progenitor_1_curp", "progenitor_2_curp"):
        issues += validate_curp(getattr(data, field), field)
    if data.curp and data.curp in (data.progenitor_1_curp, data.progenitor_2_curp):
        issues.append(ValidationIssue("curp", "curp_repetida", "La CURP de la persona registrada es igual a la de un progenitor."))
    return issues


# --------------------------------------------------------------------------- acta de defunción

def _years_between(start: date, end: date) -> int:
    return end.year - start.year - ((end.month, end.day) < (start.month, start.day))


def validate_death_certificate(data: DeathCertificateData, today: date | None = None) -> list[ValidationIssue]:
    today = today or date.today()
    issues: list[ValidationIssue] = []
    for field in ("fecha_nacimiento", "fecha_defuncion", "fecha_registro"):
        issues += _check_iso_date(field, getattr(data, field))

    born = parse_iso_date(data.fecha_nacimiento)
    died = parse_iso_date(data.fecha_defuncion)
    registered = parse_iso_date(data.fecha_registro)
    for field, value in (("fecha_defuncion", died), ("fecha_registro", registered)):
        if value and value > today:
            issues.append(ValidationIssue(field, "fecha_futura", f"La {field.replace('_', ' ')} está en el futuro."))
    if died and registered and registered < died:
        issues.append(ValidationIssue("fecha_registro", "fechas_incoherentes", "El registro es anterior a la defunción."))
    if born and died and died < born:
        issues.append(ValidationIssue("fecha_defuncion", "fechas_incoherentes", "La defunción es anterior al nacimiento."))

    if data.identificador_electronico is not None and not data.identificador_electronico.isdigit():
        issues.append(ValidationIssue("identificador_electronico", "identificador_formato", "El identificador electrónico debe tener solo dígitos.", "warning"))

    issues += validate_curp(data.curp)
    issues += check_curp_vs_person(
        data.curp, fecha_nacimiento=data.fecha_nacimiento, sexo_hm=data.sexo,
        primer_apellido=data.primer_apellido, segundo_apellido=data.segundo_apellido, nombres=data.nombres,
    )

    # La edad impresa contra la que dan las fechas (la de nacimiento o, si no viene, la de la CURP).
    if data.edad is not None:
        if not data.edad.isdigit() or int(data.edad) > 130:
            issues.append(ValidationIssue("edad", "edad_formato", f"'{data.edad}' no parece una edad en años.", "warning"))
        elif died:
            birth = born or (parse_iso_date(_curp_birth_iso(data.curp)) if data.curp and CURP_RE.match(data.curp) else None)
            if birth and birth <= died and abs(_years_between(birth, died) - int(data.edad)) > 1:
                issues.append(ValidationIssue(
                    "edad", "edad_incoherente",
                    f"La edad ({data.edad}) no corresponde a las fechas ({_years_between(birth, died)} años).", "warning"))
    return issues


# --------------------------------------------------------------------------- carátula bancaria

# Código de banco (3 primeros dígitos de la CLABE) → nombre corto y formas en que se imprime.
# TODO: verificar tipo — catálogo parcial de los bancos más comunes; confirmar contra el de Banxico/SPEI.
BANK_CODES: dict[str, tuple[str, tuple[str, ...]]] = {
    "002": ("BANAMEX", ("BANAMEX", "CITIBANAMEX", "BANCO NACIONAL DE MEXICO")),
    "012": ("BBVA", ("BBVA", "BANCOMER")),
    "014": ("SANTANDER", ("SANTANDER",)),
    "019": ("BANJERCITO", ("BANJERCITO",)),
    "021": ("HSBC", ("HSBC",)),
    "030": ("BAJIO", ("BAJIO",)),
    "036": ("INBURSA", ("INBURSA",)),
    "042": ("MIFEL", ("MIFEL",)),
    "044": ("SCOTIABANK", ("SCOTIABANK", "SCOTIA")),
    "058": ("BANREGIO", ("BANREGIO", "HEY BANCO")),
    "059": ("INVEX", ("INVEX",)),
    "062": ("AFIRME", ("AFIRME",)),
    "072": ("BANORTE", ("BANORTE",)),
    "112": ("MONEX", ("MONEX",)),
    "113": ("VE POR MAS", ("VE POR MAS", "BX+")),
    "127": ("AZTECA", ("AZTECA",)),
    "128": ("AUTOFIN", ("AUTOFIN",)),
    "130": ("COMPARTAMOS", ("COMPARTAMOS",)),
    "132": ("MULTIVA", ("MULTIVA",)),
    "133": ("ACTINVER", ("ACTINVER",)),
    "136": ("INTERCAM", ("INTERCAM",)),
    "137": ("BANCOPPEL", ("BANCOPPEL", "COPPEL")),
    "140": ("CONSUBANCO", ("CONSUBANCO",)),
    "143": ("CIBANCO", ("CIBANCO",)),
    "152": ("BANCREA", ("BANCREA",)),
    "156": ("SABADELL", ("SABADELL",)),
    "166": ("BANCO DEL BIENESTAR", ("BIENESTAR", "BANSEFI")),
    "638": ("NU", ("NU MEXICO", "NUBANK")),
    "646": ("STP", ("STP", "SISTEMA DE TRANSFERENCIAS Y PAGOS")),
    "722": ("MERCADO PAGO", ("MERCADO PAGO",)),
}

CLABE_RE = re.compile(r"^\d{18}$")
RFC_RE = re.compile(r"^[A-ZÑ&]{3,4}\d{6}[A-Z\d]{3}$")
_RFC_GENERIC = {"XAXX010101000", "XEXX010101000"}
_RFC_VALUES = {**{str(i): i for i in range(10)}, **{c: 10 + i for i, c in enumerate("ABCDEFGHIJKLMN")}, "&": 24,
               **{c: 25 + i for i, c in enumerate("OPQRSTUVWXYZ")}, " ": 37, "Ñ": 38}


def clabe_check_digit(clabe17: str) -> int:
    """Dígito de control de la CLABE: pesos 3, 7, 1 sobre los 17 primeros dígitos, módulo 10."""
    total = sum((int(d) * w) % 10 for d, w in zip(clabe17, (3, 7, 1) * 6))
    return (10 - total % 10) % 10


def rfc_check_digit(rfc12: str) -> str:
    """Dígito verificador del RFC (algoritmo del SAT); las personas morales se rellenan con un espacio."""
    base = rfc12.rjust(12)
    total = sum(_RFC_VALUES.get(c, 0) * (13 - i) for i, c in enumerate(base))
    digit = 11 - total % 11
    return "0" if digit == 11 else "A" if digit == 10 else str(digit)


def bank_from_clabe(clabe: str | None) -> str | None:
    return BANK_CODES[clabe[:3]][0] if clabe and clabe[:3] in BANK_CODES else None


def _fold(text: str) -> str:
    plain = unicodedata.normalize("NFKD", text.upper())
    return "".join(c for c in plain if not unicodedata.combining(c))


def _rfc_matches_name(rfc: str, titular: str) -> bool:
    """Las 4 letras del RFC contra el nombre, en orden "nombre apellidos" o "apellidos nombre"."""
    words = _curp_words(titular)
    if len(words) < 2:
        return True
    orders = [(words[-2], words[-1], " ".join(words[:-2])), (words[0], words[1], " ".join(words[2:]))]
    if len(words) == 2:
        orders = [(words[1], None, words[0]), (words[0], None, words[1])]
    for paterno, materno, nombres in orders:
        expected = curp_name_letters(paterno, materno, nombres or None)
        if expected and (rfc[:4] == expected or (rfc[1] == "X" and rfc[0] + rfc[2:4] == expected[0] + expected[2:])):
            return True
    return False


def validate_bank_statement(data: BankStatementData, today: date | None = None) -> list[ValidationIssue]:
    today = today or date.today()
    issues: list[ValidationIssue] = []

    if data.clabe is None:
        issues.append(ValidationIssue("clabe", "clabe_no_visible", "No se encontró la CLABE interbancaria."))
    elif not CLABE_RE.match(data.clabe):
        issues.append(ValidationIssue("clabe", "clabe_formato", "La CLABE debe tener 18 dígitos."))
    elif clabe_check_digit(data.clabe[:17]) != int(data.clabe[17]):
        issues.append(ValidationIssue("clabe", "clabe_digito_control", "El dígito de control de la CLABE no cuadra: revisar la lectura."))
    else:
        code_bank = bank_from_clabe(data.clabe)
        if code_bank is None:
            issues.append(ValidationIssue("clabe", "banco_desconocido", f"El código de banco {data.clabe[:3]} no está en el catálogo.", "warning"))
        elif data.banco and not any(alias in _fold(data.banco) for alias in BANK_CODES[data.clabe[:3]][1]):
            issues.append(ValidationIssue("banco", "banco_vs_clabe", f"La CLABE es de {code_bank} y el banco impreso es otro.", "warning"))
        account = (data.numero_cuenta or "").lstrip("0")
        if account and account not in data.clabe[6:17]:
            issues.append(ValidationIssue("numero_cuenta", "cuenta_vs_clabe", "El número de cuenta no aparece dentro de la CLABE.", "warning"))

    if data.rfc is None:
        issues.append(ValidationIssue("rfc", "rfc_no_visible", "No se encontró el RFC del titular."))
    elif not RFC_RE.match(data.rfc) or parse_iso_date(f"20{data.rfc[-9:-7]}-{data.rfc[-7:-5]}-{data.rfc[-5:-3]}") is None:
        issues.append(ValidationIssue("rfc", "rfc_formato", f"'{data.rfc}' no tiene el formato de un RFC."))
    elif data.rfc in _RFC_GENERIC:
        issues.append(ValidationIssue("rfc", "rfc_generico", "Es el RFC genérico de público en general, no el del titular.", "warning"))
    else:
        if rfc_check_digit(data.rfc[:-1]) != data.rfc[-1]:
            issues.append(ValidationIssue("rfc", "rfc_digito_verificador", "El dígito verificador del RFC no cuadra: revisar la lectura.", "warning"))
        if len(data.rfc) == 12:
            issues.append(ValidationIssue("rfc", "rfc_persona_moral", "El RFC es de una persona moral (empresa), no de una persona.", "warning"))
        elif data.titular and not _rfc_matches_name(data.rfc, data.titular):
            issues.append(ValidationIssue("rfc", "rfc_vs_titular", "Las iniciales del RFC no corresponden al nombre del titular.", "warning"))

    if data.tipo_cuenta == "credito":
        issues.append(ValidationIssue("tipo_cuenta", "cuenta_no_debito", "Es una tarjeta de crédito; se pide una cuenta de débito."))
    elif data.tipo_cuenta is None:
        issues.append(ValidationIssue("tipo_cuenta", "tipo_cuenta_no_identificado", "No se distingue si la cuenta es de débito.", "warning"))

    issues += _check_iso_date("fecha_documento", data.fecha_documento)
    issued = parse_iso_date(data.fecha_documento)
    if issued and issued > today:
        issues.append(ValidationIssue("fecha_documento", "fecha_futura", "La fecha del documento está en el futuro."))
    return issues


# --------------------------------------------------------------------------- licencia para conducir

# TODO: verificar tipo — formato del folio a confirmar con licencias reales: se aceptan 6-15
# letras/dígitos con al menos 4 dígitos (cubre "A12345678", "CDMX0012345", etc.).
LICENSE_NUMBER_RE = re.compile(r"^(?=(?:\D*\d){4})[A-Z0-9]{6,15}$")
# Tipos de licencia de la CDMX: A (particular) a E; algunos llevan subtipo numérico ("E1").
LICENSE_TYPE_RE = re.compile(r"^[A-E]\d?$")


def validate_driver_license(data: DriverLicenseData, today: date | None = None) -> list[ValidationIssue]:
    today = today or date.today()
    issues: list[ValidationIssue] = []
    issues += validate_curp(data.curp)
    issues += _check_iso_date("fecha_expedicion", data.fecha_expedicion)

    issued = parse_iso_date(data.fecha_expedicion)
    if issued and issued > today:
        issues.append(ValidationIssue("fecha_expedicion", "fecha_futura", "La fecha de expedición está en el futuro."))
    if issued and data.curp and CURP_RE.match(data.curp):
        born = parse_iso_date(_curp_birth_iso(data.curp))
        if born and issued < born:
            issues.append(ValidationIssue("fecha_expedicion", "fechas_incoherentes",
                                          "La licencia se expidió antes de la fecha de nacimiento de la CURP."))

    if data.numero_licencia is not None and not LICENSE_NUMBER_RE.match(data.numero_licencia):
        issues.append(ValidationIssue("numero_licencia", "folio_formato",
                                      f"'{data.numero_licencia}' no parece un número de licencia.", "warning"))
    if data.tipo is not None and not LICENSE_TYPE_RE.match(data.tipo):
        issues.append(ValidationIssue("tipo", "tipo_formato", f"Tipo de licencia desconocido: '{data.tipo}'.", "warning"))

    if data.vigencia is not None and data.vigencia != "PERMANENTE":
        expiry = parse_iso_date(data.vigencia)
        if expiry is None:
            issues.append(ValidationIssue("vigencia", "vigencia_formato",
                                          f"La vigencia debe ser 'PERMANENTE' o una fecha YYYY-MM-DD, no '{data.vigencia}'."))
        elif expiry < today:
            issues.append(ValidationIssue("vigencia", "documento_vencido", f"La licencia venció el {expiry.isoformat()}."))

    if data.entidad is not None and data.entidad != CDMX:
        issues.append(ValidationIssue("entidad", "entidad_no_soportada",
                                      f"Licencia de {data.entidad}: las reglas están hechas para la de la CDMX; revisar.",
                                      "warning"))
    if data.tiene_qr is False:
        issues.append(ValidationIssue("tiene_qr", "qr_no_detectado", "No se encontró el código QR (abajo a la derecha).", "warning"))
    # Sin aviso por la firma: la licencia real del diseño 2026 no la trae en el frente (lleva el
    # escudo en esa esquina); `tiene_firma` queda solo como dato.
    return issues


def _curp_birth_iso(curp: str) -> str | None:
    """Fecha de nacimiento de la CURP (AAMMDD); el siglo sale del carácter 17 (dígito = 1900s, letra = 2000s)."""
    century = 1900 if curp[16].isdigit() else 2000
    try:
        return date(century + int(curp[4:6]), int(curp[6:8]), int(curp[8:10])).isoformat()
    except ValueError:
        return None