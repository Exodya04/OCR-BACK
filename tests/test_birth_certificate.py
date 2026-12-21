"""Acta de nacimiento (formato único) con salidas de OCR simuladas. Todos los datos son ficticios."""

from datetime import date

from ocr_layout import OcrPage
from ocr_parsers import parse_page
from schemas import DocumentType
from test_ocr_parsers import box
from validators import curp_check_digit, curp_name_letters, validate_birth_certificate


def _curp(prefix17: str) -> str:
    return prefix17 + str(curp_check_digit(prefix17))


CURP = _curp("PELJ900517HDFRPN0")          # JUAN PEREZ LOPEZ
CURP_PADRE = _curp("PEGL600304HDFRRS0")    # JOSE LUIS PEREZ GARCIA
CURP_MADRE = _curp("LOMM620821MDFPRR0")    # MARIA LOPEZ MARTINEZ


def _parent_block(y: float, header: str, nombres: str, primero: str, segundo: str, curp: str) -> list:
    return [
        box(header, 60, y, 200),
        box("Nombre(s):", 60, y + 40), box("Primer Apellido:", 500, y + 40), box("Segundo Apellido:", 950, y + 40),
        box(nombres, 60, y + 70), box(primero, 500, y + 70), box(segundo, 950, y + 70),
        box("Nacionalidad:", 60, y + 120), box("CURP:", 500, y + 120),
        box("MEXICANA", 60, y + 150), box(curp, 500, y + 150, 400),
    ]


def acta_page(curp: str = CURP, parents_in_columns: bool = False) -> OcrPage:
    lines = [
        box("ESTADOS UNIDOS MEXICANOS", 60, 20, 500), box("IDENTIFICADOR ELECTRÓNICO", 1100, 20, 400),
        box("09002001201700123", 1100, 50, 300),
        box("ACTA DE NACIMIENTO", 500, 70, 400),
        box("Entidad de Registro", 60, 120), box("Municipio de Registro", 500, 120),
        box("Oficialía", 950, 120, 200), box("Fecha de Registro", 1200, 120, 250),
        box("CIUDAD DE MÉXICO", 60, 150), box("CUAUHTÉMOC", 500, 150), box("0001", 950, 150, 120),
        box("05/06/1990", 1200, 150, 200),
        box("Libro", 60, 200, 120), box("Número de Acta", 500, 200),
        box("0012", 60, 230, 120), box("00345", 500, 230, 120),
        box("DATOS DE LA PERSONA REGISTRADA", 60, 290, 700),
        box("Nombre(s):", 60, 330), box("Primer Apellido:", 500, 330), box("Segundo Apellido:", 950, 330),
        box("JUAN", 60, 360), box("PÉREZ", 500, 360), box("LÓPEZ", 950, 360),
        box("Sexo:", 60, 420, 120), box("Fecha de Nacimiento:", 500, 420), box("Lugar de Nacimiento:", 950, 420),
        box("HOMBRE", 60, 450, 150), box("17/05/1990", 500, 450, 200),
        box("CUAUHTÉMOC, CIUDAD DE MÉXICO", 950, 450, 500),
        box("Clave Única de Registro de Población", 60, 510, 600), box(curp, 60, 540, 400),
        box("DATOS DE FILIACIÓN DE LA PERSONA REGISTRADA", 60, 600, 800),
    ]
    if parents_in_columns:
        lines += [
            box("PADRE", 60, 640, 150), box("MADRE", 820, 640, 150),
            box("Nombre:", 60, 680, 150), box("JOSE LUIS PEREZ GARCIA", 60, 710, 500),
            box("Nombre:", 820, 680, 150), box("MARIA LOPEZ MARTINEZ", 820, 710, 500),
            box("CURP:", 60, 760, 150), box(CURP_PADRE, 60, 790, 400),
            box("CURP:", 820, 760, 150), box(CURP_MADRE, 820, 790, 400),
        ]
    else:
        lines += _parent_block(640, "PADRE", "JOSE LUIS", "PEREZ", "GARCIA", CURP_PADRE)
        lines += _parent_block(850, "MADRE", "MARIA", "LOPEZ", "MARTINEZ", CURP_MADRE)
    lines.append(box("ANOTACIONES MARGINALES", 60, 1080, 500))
    return OcrPage(width=1600, height=1200, lines=lines)


def test_birth_certificate_extracts_and_validates():
    parsed = parse_page(acta_page())
    assert parsed.classification.document_type is DocumentType.ACTA_NACIMIENTO
    d = parsed.data
    assert (d.nombres, d.primer_apellido, d.segundo_apellido) == ("JUAN", "PÉREZ", "LÓPEZ")
    assert d.sexo == "H"
    assert d.fecha_nacimiento == "1990-05-17"
    assert d.lugar_nacimiento == "CUAUHTÉMOC, CIUDAD DE MÉXICO"
    assert d.curp == CURP
    assert d.identificador_electronico == "09002001201700123"
    assert (d.entidad_registro, d.municipio_registro) == ("CIUDAD DE MÉXICO", "CUAUHTÉMOC")
    assert (d.oficialia, d.libro, d.numero_acta) == ("0001", "0012", "00345")
    assert d.fecha_registro == "1990-06-05"
    assert (d.progenitor_1_nombre, d.progenitor_1_curp, d.progenitor_1_nacionalidad) == ("JOSE LUIS PEREZ GARCIA", CURP_PADRE, "MEXICANA")
    assert (d.progenitor_2_nombre, d.progenitor_2_curp) == ("MARIA LOPEZ MARTINEZ", CURP_MADRE)
    assert validate_birth_certificate(d, today=date(2026, 12, 21)) == []


def test_parents_side_by_side_with_full_name():
    d = parse_page(acta_page(parents_in_columns=True)).data
    assert (d.progenitor_1_nombre, d.progenitor_1_curp) == ("JOSE LUIS PEREZ GARCIA", CURP_PADRE)
    assert (d.progenitor_2_nombre, d.progenitor_2_curp) == ("MARIA LOPEZ MARTINEZ", CURP_MADRE)


def test_registered_person_curp_is_not_taken_from_parents():
    # Sin CURP legible del registrado, no se usa la de un progenitor.
    d = parse_page(acta_page(curp="CURP ILEGIBLE")).data
    assert d.curp is None
    assert d.progenitor_1_curp == CURP_PADRE


def test_validation_catches_inconsistencies():
    d = parse_page(acta_page()).data
    bad = d.model_copy(update={
        "fecha_registro": "1989-01-01",           # antes de nacer
        "sexo": "M",                               # la CURP dice H
        "primer_apellido": "GOMEZ",                # la CURP empieza con PE
    })
    codes = {i.code for i in validate_birth_certificate(bad, today=date(2026, 12, 21))}
    assert {"fechas_incoherentes", "curp_vs_sexo", "curp_vs_nombre"} <= codes


def test_curp_name_letters_rules():
    assert curp_name_letters("PÉREZ", "LÓPEZ", "JUAN") == "PELJ"
    assert curp_name_letters("DE LA CRUZ", "GARCÍA", "MARÍA GUADALUPE") == "CUGG"   # partículas y MARIA
    assert curp_name_letters("PEÑA", None, "ANA") == "PEXA"                          # sin 2.º apellido
    assert curp_name_letters("ÑUÑEZ", "RUIZ", "JOSE") == "XURJ"                      # Ñ → X
