from datetime import date

from schemas import INEData, PassportData
from validators import curp_check_digit, mrz_check_digit, validate_ine, validate_passport

# Ejemplo del Doc 9303 de ICAO (pasaporte de "ANNA MARIA ERIKSSON", Utopía).
ICAO_LINE1 = "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<"
ICAO_LINE2 = "L898902C36UTO7408122F1204159ZE184226B<<<<<10"


def _passport(**overrides) -> PassportData:
    base = dict(
        illegible_fields=[], tipo="P", codigo_pais_emisor="UTO", numero_pasaporte="L898902C3",
        apellidos="ERIKSSON", nombres="ANNA MARIA", nacionalidad="UTO", fecha_nacimiento="1974-08-12",
        sexo="F", lugar_nacimiento=None, fecha_expedicion=None, fecha_caducidad="2012-04-15",
        autoridad=None, curp=None, mrz_linea_1=ICAO_LINE1, mrz_linea_2=ICAO_LINE2,
    )
    base.update(overrides)
    return PassportData(**base)


def _curp(prefix17: str) -> str:
    return prefix17 + str(curp_check_digit(prefix17))


def _ine(**overrides) -> INEData:
    base = dict(
        illegible_fields=[], side="anverso", nombre="JUAN", apellido_paterno="PEREZ",
        apellido_materno="LOPEZ", sexo="H", fecha_nacimiento="1990-05-17", domicilio=None,
        curp=_curp("PELJ900517HDFRPN0"), clave_elector="PRLPJN90051709H100",
        anio_registro="2008 00", seccion="1234", vigencia="2023 - 2033", mrz=None,
    )
    base.update(overrides)
    return INEData(**base)


def test_mrz_check_digit_icao_sample():
    assert mrz_check_digit("L898902C3") == 6
    assert mrz_check_digit("740812") == 2
    assert mrz_check_digit("120415") == 9


def test_valid_passport_only_reports_expiry():
    issues = validate_passport(_passport(), today=date(2026, 12, 17))
    assert [i.code for i in issues] == ["documento_vencido"]


def test_passport_not_expired_has_no_issues():
    assert validate_passport(_passport(), today=date(2010, 1, 1)) == []


def test_passport_mrz_tampered_digit_is_unverifiable_not_inconsistent():
    tampered = ICAO_LINE2[:9] + "7" + ICAO_LINE2[10:]
    issues = validate_passport(_passport(mrz_linea_2=tampered, numero_pasaporte="X12345678"), today=date(2010, 1, 1))
    assert [(i.code, i.severity) for i in issues] == [("mrz_no_verificable", "warning")]
    assert "numero_pasaporte" in issues[0].message


def test_passport_visual_vs_mrz_mismatch():
    issues = validate_passport(_passport(numero_pasaporte="X12345678"), today=date(2010, 1, 1))
    assert any(i.code == "mrz_vs_visual" and i.field == "numero_pasaporte" for i in issues)


def test_valid_ine_has_no_issues():
    assert validate_ine(_ine(), today=date(2026, 12, 17)) == []


def test_ine_bad_curp_digit():
    good = _ine().curp
    bad = good[:17] + str((int(good[17]) + 1) % 10)
    codes = {i.code for i in validate_ine(_ine(curp=bad), today=date(2026, 12, 17))}
    assert "curp_digito" in codes


def test_ine_expired_and_inconsistent_birth_date():
    issues = validate_ine(_ine(vigencia="2015 - 2025", fecha_nacimiento="1991-05-17"), today=date(2026, 12, 17))
    codes = {i.code for i in issues}
    assert {"documento_vencido", "curp_vs_fecha_nacimiento"} <= codes
