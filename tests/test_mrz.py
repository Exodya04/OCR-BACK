from mrz import find_mrz, normalize_mrz_text, parse_td1, parse_td3
from validators import mrz_check_digit

ICAO_LINE1 = "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<"
ICAO_LINE2 = "L898902C36UTO7408122F1204159ZE184226B<<<<<10"


def build_td1(number="123456789", birth="900517", sex="H", expiry="331231",
              names="PEREZ<LOPEZ<<JUAN<CARLOS") -> list[str]:
    line1 = ("IDMEX" + number + str(mrz_check_digit(number)) + "<<0123456789012")[:30].ljust(30, "<")
    line2 = birth + str(mrz_check_digit(birth)) + sex + expiry + str(mrz_check_digit(expiry)) + "MEX" + "<" * 11
    composite = line1[5:30] + line2[0:7] + line2[8:15] + line2[18:29]
    line2 += str(mrz_check_digit(composite))
    return [line1, line2, names.ljust(30, "<")]


def test_td3_icao_sample():
    result = parse_td3(ICAO_LINE1, ICAO_LINE2)
    assert result.checks_ok
    assert result.document_number == "L898902C3"
    assert result.surnames == "ERIKSSON"
    assert result.given_names == "ANNA MARIA"
    assert result.birth_date == "1974-08-12"
    assert result.expiry_date == "2012-04-15"
    assert result.sex == "F"


def test_td3_repairs_ocr_confusions():
    # El OCR leyó 'O' en lugar de '0' en el número y en la fecha, y espacios en medio.
    noisy = "L8989O2C36UTO74O8122F1204159ZE184226B<<<<<10"
    result = parse_td3(ICAO_LINE1, noisy[:20] + " " + noisy[20:])
    assert result.checks_ok
    assert result.document_number == "L898902C3"
    assert result.birth_date == "1974-08-12"


def test_td3_detects_wrong_check_digit():
    tampered = ICAO_LINE2[:9] + "7" + ICAO_LINE2[10:]
    assert parse_td3(ICAO_LINE1, tampered).checks_ok is False


def test_td1_ine_reverse():
    result = parse_td1(*build_td1())
    assert result.checks_ok
    assert result.issuing_state == "MEX"
    assert result.document_number == "123456789"
    assert result.surnames == "PEREZ LOPEZ"
    assert result.given_names == "JUAN CARLOS"
    assert result.birth_date == "1990-05-17"
    assert result.expiry_date == "2033-12-31"


def test_find_mrz_among_other_lines():
    lines = ["INSTITUTO NACIONAL ELECTORAL", "Firma", *build_td1()]
    result = find_mrz(lines)
    assert result is not None and result.format == "TD1" and result.checks_ok


def test_normalize_turns_k_between_fillers_into_filler():
    assert normalize_mrz_text("ANNA<K<MARIA «<") == "ANNA<<<MARIA<<"
