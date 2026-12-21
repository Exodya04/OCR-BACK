"""Pasaporte: MRZ dañada por el OCR, CURP mexicana y comparación de nombres contra la MRZ."""

from datetime import date

from mrz import find_mrz
from schemas import PassportData
from validators import curp_check_digit, mrz_check_digit, nationality_code, validate_passport
from test_mrz import ICAO_LINE1, ICAO_LINE2

CURP = "PELJ900517HDFRPN0" + str(curp_check_digit("PELJ900517HDFRPN0"))


def build_td3(surnames: str, given: str, *, number="G12345678", nat="MEX", birth="900517", sex="M",
              expiry="300101", personal="") -> tuple[str, str]:
    line1 = f"P<{nat}{surnames.replace(' ', '<')}<<{given.replace(' ', '<')}".ljust(44, "<")[:44]
    personal = personal.ljust(14, "<")[:14]
    body = (number + str(mrz_check_digit(number)) + nat + birth + str(mrz_check_digit(birth)) + sex
            + expiry + str(mrz_check_digit(expiry)) + personal + str(mrz_check_digit(personal)))
    composite = body[0:10] + body[13:20] + body[21:43]
    return line1, body + str(mrz_check_digit(composite))


def _mx_passport(**overrides) -> PassportData:
    l1, l2 = build_td3("PEREZ LOPEZ", "JUAN", personal=CURP[:14])
    base = dict(
        illegible_fields=[], tipo="P", codigo_pais_emisor="MEX", numero_pasaporte="G12345678",
        apellidos="PÉREZ LÓPEZ", nombres="JUAN", nacionalidad="MEXICANA", fecha_nacimiento="1990-05-17",
        sexo="M", lugar_nacimiento="CIUDAD DE MEXICO", fecha_expedicion="2024-01-01", fecha_caducidad="2030-01-01",
        autoridad="SRE", curp=CURP, mrz_linea_1=l1, mrz_linea_2=l2,
    )
    base.update(overrides)
    return PassportData(**base)


def test_mexican_passport_is_consistent():
    assert validate_passport(_mx_passport(), today=date(2026, 12, 21)) == []


def test_name_mismatch_and_nationality_and_curp():
    issues = validate_passport(
        _mx_passport(apellidos="GOMEZ LOPEZ", nacionalidad="COLOMBIANA",
                     curp="GOLJ900517HDFMPN0" + str(curp_check_digit("GOLJ900517HDFMPN0"))),
        today=date(2026, 12, 21),
    )
    fields = {(i.field, i.code) for i in issues}
    assert ("apellidos", "mrz_vs_visual") in fields
    assert ("nacionalidad", "mrz_vs_visual") in fields
    assert ("curp", "mrz_vs_visual") in fields


def test_hyphen_and_german_transliteration_are_not_discrepancies():
    l1, l2 = build_td3("PEREZ GARCIA", "ANA", personal="")
    data = _mx_passport(apellidos="PÉREZ-GARCÍA", nombres="ANA", curp=None, mrz_linea_1=l1, mrz_linea_2=l2)
    assert validate_passport(data, today=date(2026, 12, 21)) == []

    l1, l2 = build_td3("MUELLER", "JOERG", nat="D<<", personal="")
    data = _mx_passport(apellidos="MÜLLER", nombres="JÖRG", nacionalidad="DEUTSCH", curp=None,
                        codigo_pais_emisor="D", mrz_linea_1=l1, mrz_linea_2=l2)
    assert validate_passport(data, today=date(2026, 12, 21)) == []


def test_expired_and_incoherent_dates():
    codes = {i.code for i in validate_passport(_mx_passport(fecha_expedicion="2031-01-01"), today=date(2026, 12, 21))}
    assert "fechas_incoherentes" in codes
    codes = {i.code for i in validate_passport(_mx_passport(), today=date(2031, 1, 1))}
    assert "documento_vencido" in codes


def test_nationality_codes():
    assert nationality_code("MEXICANA/MEXICAN") == "MEX"
    assert nationality_code("UNITED STATES OF AMERICA") == "USA"
    assert nationality_code("UTO") == "UTO"
    assert nationality_code("UTOPIANA") is None


def test_mrz_line2_without_fillers_is_found():
    # Pasaporte mexicano: la CURP llena el número personal y el renglón 2 no trae ningún '<'.
    l1, l2 = build_td3("PEREZ LOPEZ", "JUAN", personal=CURP[:14])
    assert "<" not in l2
    result = find_mrz(["PASAPORTE", l1, l2])
    assert result is not None and result.checks_ok
    assert result.document_number == "G12345678"


def test_missing_mrz_is_a_warning():
    issues = validate_passport(_mx_passport(mrz_linea_1=None, mrz_linea_2=None), today=date(2026, 12, 21))
    assert [(i.code, i.severity) for i in issues] == [("mrz_ausente", "warning")]


def test_mrz_when_ocr_drops_a_filler_char():
    result = find_mrz([ICAO_LINE1[:-3], ICAO_LINE2])
    assert result is not None and result.checks_ok
    assert result.birth_date == "1974-08-12"


def test_mrz_when_both_lines_are_merged():
    for line1 in (ICAO_LINE1, ICAO_LINE1[:-1]):   # con y sin un '<' perdido
        result = find_mrz([line1 + ICAO_LINE2])
        assert result is not None and result.checks_ok, line1
        assert result.document_number == "L898902C3"
