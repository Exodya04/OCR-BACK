"""Acta de defunción (formato único) con salidas de OCR simuladas. Todos los datos son ficticios.

El acomodo de etiquetas sigue el del acta de nacimiento; falta confirmarlo con actas reales.
"""

from datetime import date

from ocr_layout import OcrPage
from ocr_parsers import parse_page
from schemas import DeathCertificateData, DocumentType
from test_birth_certificate import _curp, acta_page
from test_ocr_parsers import box
from validators import validate_death_certificate

CURP = _curp("PELJ500517HDFRPN0")          # JUAN PEREZ LOPEZ, nacido el 17/05/1950
CURP_CONYUGE = _curp("GOMA520210MDFMRN0")  # ANA GOMEZ MARTINEZ


def death_page(curp: str = CURP, title: bool = True, edad: str = "73 AÑOS") -> OcrPage:
    lines = [
        box("ESTADOS UNIDOS MEXICANOS", 60, 20, 500), box("IDENTIFICADOR ELECTRÓNICO", 1100, 20, 400),
        box("09002001202400456", 1100, 50, 300),
        box("REGISTRO CIVIL", 60, 70, 300),
        box("Entidad de Registro", 60, 120), box("Municipio de Registro", 500, 120),
        box("Oficialía", 950, 120, 200), box("Fecha de Registro", 1200, 120, 250),
        box("CIUDAD DE MÉXICO", 60, 150), box("CUAUHTÉMOC", 500, 150), box("0003", 950, 150, 120),
        box("12/03/2024", 1200, 150, 200),
        box("Libro", 60, 200, 120), box("Número de Acta", 500, 200),
        box("0002", 60, 230, 120), box("00789", 500, 230, 120),
        box("DATOS DE LA PERSONA FALLECIDA", 60, 290, 700),
        box("Nombre(s):", 60, 330), box("Primer Apellido:", 500, 330), box("Segundo Apellido:", 950, 330),
        box("JUAN", 60, 360), box("PÉREZ", 500, 360), box("LÓPEZ", 950, 360),
        box("Sexo:", 60, 420, 120), box("Edad:", 500, 420, 120), box("Estado Civil:", 950, 420, 250),
        box("HOMBRE", 60, 450, 150), box(edad, 500, 450, 150), box("CASADO", 950, 450, 200),
        box("Nacionalidad:", 60, 510), box("Clave Única de Registro de Población", 500, 510, 600),
        box("MEXICANA", 60, 540), box(curp, 500, 540, 400),
        box("DATOS DE LA DEFUNCIÓN", 60, 600, 700),
        box("Fecha de Defunción:", 60, 640), box("Lugar de Defunción:", 500, 640),
        box("Folio del Certificado de Defunción:", 1100, 640, 450),
        box("10/03/2024", 60, 670, 200), box("CUAUHTÉMOC, CIUDAD DE MÉXICO", 500, 670, 500),
        box("240123456", 1100, 670, 250),
        box("Causa de la defunción:", 60, 720), box("INSUFICIENCIA FICTICIA", 500, 720, 400),
        box("DATOS DEL CÓNYUGE", 60, 780, 500),
        box("Nombre(s):", 60, 820), box("Primer Apellido:", 500, 820), box("Segundo Apellido:", 950, 820),
        box("ANA", 60, 850), box("GÓMEZ", 500, 850), box("MARTÍNEZ", 950, 850),
        box("CURP:", 60, 900, 150), box(CURP_CONYUGE, 60, 930, 400),
        box("DATOS DEL DECLARANTE", 60, 990, 500),
        box("Nombre(s):", 60, 1030), box("Primer Apellido:", 500, 1030), box("Segundo Apellido:", 950, 1030),
        box("LUIS", 60, 1060), box("PÉREZ", 500, 1060), box("GÓMEZ", 950, 1060),
        box("Parentesco:", 60, 1110), box("HIJO", 60, 1140, 150),
        box("ANOTACIONES", 60, 1200, 300),
    ]
    if title:
        lines.append(box("ACTA DE DEFUNCIÓN", 500, 70, 400))
    return OcrPage(width=1600, height=1300, lines=lines)


def test_death_certificate_extracts_and_validates():
    parsed = parse_page(death_page())
    assert parsed.classification.document_type is DocumentType.ACTA_DEFUNCION
    d = parsed.data
    assert (d.nombres, d.primer_apellido, d.segundo_apellido) == ("JUAN", "PÉREZ", "LÓPEZ")
    assert (d.sexo, d.edad, d.estado_civil, d.nacionalidad) == ("H", "73", "CASADO", "MEXICANA")
    assert d.curp == CURP
    assert (d.fecha_defuncion, d.lugar_defuncion) == ("2024-03-10", "CUAUHTÉMOC, CIUDAD DE MÉXICO")
    assert d.folio_certificado_defuncion == "240123456"
    assert (d.entidad_registro, d.municipio_registro, d.oficialia) == ("CIUDAD DE MÉXICO", "CUAUHTÉMOC", "0003")
    assert (d.fecha_registro, d.libro, d.numero_acta) == ("2024-03-12", "0002", "00789")
    assert d.identificador_electronico == "09002001202400456"
    assert d.conyuge_nombre == "ANA GÓMEZ MARTÍNEZ"
    assert (d.declarante_nombre, d.declarante_parentesco) == ("LUIS PÉREZ GÓMEZ", "HIJO")
    assert validate_death_certificate(d, today=date(2025, 1, 1)) == []


def test_cause_of_death_is_not_extracted():
    data = parse_page(death_page()).data.model_dump()
    assert "causa" not in " ".join(data)
    assert "INSUFICIENCIA" not in " ".join(str(v) for v in data.values())


def test_classified_without_title_and_birth_certificate_unchanged():
    assert parse_page(death_page(title=False)).classification.document_type is DocumentType.ACTA_DEFUNCION
    assert parse_page(acta_page()).classification.document_type is DocumentType.ACTA_NACIMIENTO


def test_birth_certificate_mentioning_death_in_annotations_stays_birth():
    page = acta_page()
    page = OcrPage(width=page.width, height=page.height,
                   lines=[*page.lines, box("ANOTACIONES: SE REGISTRÓ SU DEFUNCIÓN, PERSONA FALLECIDA", 60, 1000, 900)])
    assert parse_page(page).classification.document_type is DocumentType.ACTA_NACIMIENTO


def test_deceased_curp_is_not_taken_from_spouse():
    page = death_page()
    page = OcrPage(width=page.width, height=page.height, lines=[l for l in page.lines if l.text != CURP])
    assert parse_page(page).data.curp is None


def test_validation_catches_inconsistencies():
    base = parse_page(death_page()).data.model_dump()
    bad = DeathCertificateData(**{**base, "fecha_registro": "2024-03-01", "edad": "40",
                                  "fecha_defuncion": "2026-01-01"})
    codes = {i.code for i in validate_death_certificate(bad, today=date(2025, 1, 1))}
    assert {"fecha_futura", "fechas_incoherentes", "edad_incoherente"} <= codes
    born_after = DeathCertificateData(**{**base, "fecha_nacimiento": "2024-05-01"})
    assert "fechas_incoherentes" in {i.code for i in validate_death_certificate(born_after, today=date(2025, 1, 1))}
