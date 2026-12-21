"""Parsers por reglas probados con salidas de OCR simuladas (cajas con texto y posición)."""

from datetime import date

from ocr_layout import OcrLine, OcrPage
from ocr_parsers import parse_date, parse_page
from schemas import DocumentType
from validators import curp_check_digit, validate_ine, validate_passport
from test_mrz import ICAO_LINE1, ICAO_LINE2, build_td1


def box(text: str, x: float, y: float, w: float = 300, h: float = 24, conf: float = 0.97) -> OcrLine:
    return OcrLine(text=text, confidence=conf, x0=x, y0=y, x1=x + w, y1=y + h)


CURP = "PELJ900517HDFRPN0" + str(curp_check_digit("PELJ900517HDFRPN0"))


def ine_front_page(curp_text: str = CURP, name_conf: float = 0.97) -> OcrPage:
    return OcrPage(width=1600, height=1000, lines=[
        box("MÉXICO", 40, 20), box("INSTITUTO NACIONAL ELECTORAL", 400, 20, 600),
        box("CREDENCIAL PARA VOTAR", 400, 60, 500),
        box("NOMBRE", 500, 150, 120), box("SEXO H", 1200, 150, 120),
        box("PEREZ", 500, 180, conf=name_conf), box("LOPEZ", 500, 210), box("JUAN", 500, 240),
        box("DOMICILIO", 500, 290, 160),
        box("C INSURGENTES SUR 123", 500, 320, 500), box("COL ROMA 06700", 500, 350, 500),
        box("CUAUHTEMOC, CDMX.", 500, 380, 500),
        box("CLAVE DE ELECTOR PRLPJN90051709H100", 500, 430, 700),
        box(f"CURP {curp_text}", 500, 460, 500), box("AÑO DE REGISTRO 2008 00", 1050, 460, 400),
        box("FECHA DE NACIMIENTO", 500, 500, 350), box("17/05/1990", 500, 530, 200),
        box("SECCIÓN 1234", 800, 530, 200), box("VIGENCIA 2023 - 2033", 1100, 530, 350),
    ])


def test_ine_front_extracts_and_validates():
    parsed = parse_page(ine_front_page())
    assert parsed.classification.document_type is DocumentType.INE
    assert parsed.classification.side == "anverso"
    data = parsed.data
    assert (data.apellido_paterno, data.apellido_materno, data.nombre) == ("PEREZ", "LOPEZ", "JUAN")
    assert data.curp == CURP
    assert data.clave_elector == "PRLPJN90051709H100"
    assert data.fecha_nacimiento == "1990-05-17"
    assert data.sexo == "H"
    assert data.seccion == "1234"
    assert data.vigencia == "2023 - 2033"
    assert data.anio_registro == "2008 00"
    assert data.domicilio.startswith("C INSURGENTES SUR 123")
    assert validate_ine(data, today=date(2026, 12, 17)) == []


def test_ine_front_fixes_ocr_confusion_in_curp():
    noisy = CURP[:4] + CURP[4:10].replace("0", "O") + CURP[10:]   # fecha con letra O
    parsed = parse_page(ine_front_page(curp_text=noisy))
    assert parsed.data.curp == CURP


def test_low_confidence_is_reported():
    parsed = parse_page(ine_front_page(name_conf=0.4))
    assert "nombre" in parsed.low_confidence_fields


def test_ine_reverse_from_td1():
    l1, l2, l3 = build_td1()
    page = OcrPage(width=1600, height=1000, lines=[
        box("INSTITUTO NACIONAL ELECTORAL", 100, 50, 600), box("Firma", 100, 300, 100),
        box("1234567890", 900, 300, 200), box("AAAA", 100, 400, 80), box("BBBB", 300, 400, 80),
        box(l1, 100, 800, 1300), box(l2, 100, 840, 1300), box(l3, 100, 880, 1300),
    ])
    parsed = parse_page(page)
    assert parsed.classification.side == "reverso"
    assert parsed.data.apellido_paterno == "PEREZ"
    assert parsed.data.fecha_nacimiento == "1990-05-17"
    assert parsed.data.vigencia == "2033"


def test_passport_visual_plus_mrz():
    page = OcrPage(width=1600, height=1100, lines=[
        box("PASAPORTE PASSPORT", 600, 20, 500),
        box("No. de pasaporte / Passport No.", 1100, 80, 400), box("L898902C3", 1100, 110, 200),
        box("Apellidos / Surname", 450, 160, 400), box("ERIKSSON", 450, 190),
        box("Nombres / Given names", 450, 240, 400), box("ANNA MARIA", 450, 270),
        box("Nacionalidad / Nationality", 450, 320, 400), box("UTOPIANA", 450, 350),
        box("Fecha de nacimiento / Date of birth", 450, 400, 500), box("12 AGO/AUG 1974", 450, 430),
        box("Lugar de nacimiento / Place of birth", 450, 480, 500), box("ZENITH", 450, 510),
        box("Fecha de expedición / Date of issue", 450, 560, 500), box("16 ABR/APR 2007", 450, 590),
        box("Fecha de caducidad / Date of expiry", 450, 640, 500), box("15 ABR/APR 2012", 450, 670),
        box("Autoridad / Authority", 450, 720, 400), box("PASSPORT OFFICE", 450, 750),
        box(ICAO_LINE1, 60, 950, 1480), box(ICAO_LINE2, 60, 1000, 1480),
    ])
    parsed = parse_page(page)
    assert parsed.classification.document_type is DocumentType.PASAPORTE
    data = parsed.data
    assert data.numero_pasaporte == "L898902C3"
    assert data.fecha_nacimiento == "1974-08-12"
    assert data.fecha_expedicion == "2007-04-16"
    assert data.fecha_caducidad == "2012-04-15"
    assert data.lugar_nacimiento == "ZENITH"
    assert data.sexo == "F"
    assert validate_passport(data, today=date(2010, 1, 1)) == []


def test_unknown_document():
    page = OcrPage(width=800, height=600, lines=[box("FACTURA", 10, 10), box("TOTAL 100.00", 10, 50)])
    parsed = parse_page(page)
    assert parsed.classification.document_type is DocumentType.DESCONOCIDO
    assert parsed.data is None


def test_parse_date_formats():
    assert parse_date("17/05/1990") == "1990-05-17"
    assert parse_date("17 05 1990") == "1990-05-17"
    assert parse_date("17 ENE /JAN 1990") == "1990-01-17"
    assert parse_date("sin fecha") is None
