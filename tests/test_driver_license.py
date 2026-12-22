"""Licencia para conducir CDMX 2026: parser por anclas, validación y detección visual (datos ficticios)."""

from datetime import date

import cv2
import numpy as np

from ocr_layout import OcrPage
from ocr_parsers import parse_date, parse_page
from preprocess import detect_qr, detect_signature, suppress_background_pattern
from schemas import DocumentType, DriverLicenseData
from service import MIN_DATA_FIELDS, _filled
from test_ocr_parsers import CURP, box, ine_front_page
from validators import validate_driver_license

TODAY = date(2026, 12, 22)


def license_page(*extra, tipo_inline: bool = False) -> OcrPage:
    """Anverso vertical (1000 x 1600) con el acomodo del diseño 2026."""
    lines = [
        box("CIUDAD DE MÉXICO", 40, 30, 300), box("CAPITAL DE LA TRANSFORMACIÓN", 40, 60, 400),
        box("LICENCIA PARA CONDUCIR", 40, 110, 500), box("A12345678", 700, 40, 250),
        box("PEREZ", 350, 700), box("LOPEZ", 350, 730), box("JUAN", 350, 760),
        box(f"CURP {CURP}", 300, 800, 450),
        box("EXPEDICIÓN", 80, 950, 200), box("15/01/2026", 80, 980, 200),
        box("ANTIGÜEDAD", 80, 1030, 200), box("2010-03-04", 80, 1060, 200),
        box("VIGENCIA: PERMANENTE", 80, 1110, 350),
    ]
    lines += [box("TIPO A", 700, 960, 150)] if tipo_inline else [box("TIPO", 700, 960, 100), box("A", 720, 1000, 80, h=90)]
    return OcrPage(width=1000, height=1600, lines=lines + list(extra))


def test_license_fields_from_anchors():
    parsed = parse_page(license_page())
    assert parsed.classification.document_type == DocumentType.LICENCIA_CONDUCIR
    data = parsed.data
    assert isinstance(data, DriverLicenseData)
    assert data.documento == "LICENCIA PARA CONDUCIR"
    assert data.entidad == "CIUDAD DE MEXICO"
    assert data.numero_licencia == "A12345678"
    assert data.nombre_completo == "PEREZ LOPEZ JUAN"
    assert data.curp == CURP
    assert data.fecha_expedicion == "2026-01-15"
    assert data.antiguedad == "2010-03-04"
    assert data.vigencia == "PERMANENTE"
    assert data.tipo == "A"
    assert data.tiene_qr is None and data.tiene_firma is None  # sin imagen no se revisan
    assert data.illegible_fields == []
    assert validate_driver_license(data, TODAY) == []


def test_license_type_inline_and_years_of_antiquity():
    page = license_page(tipo_inline=True)
    page.lines = [l for l in page.lines if l.text != "2010-03-04"] + [box("5 AÑOS", 80, 1060, 200)]
    data = parse_page(page).data
    assert data.tipo == "A"
    assert data.antiguedad == "5 AÑOS"


def test_missing_name_and_folio_are_marked_illegible():
    page = license_page()
    page.lines = [l for l in page.lines if l.text not in ("PEREZ", "LOPEZ", "JUAN", "A12345678")]
    data = parse_page(page).data
    assert data.nombre_completo is None and data.numero_licencia is None
    assert {"nombre_completo", "numero_licencia"} <= set(data.illegible_fields)


def test_cdmx_address_alone_is_not_a_license():
    assert parse_page(ine_front_page()).classification.document_type == DocumentType.INE


def test_iso_dates_are_read():
    assert parse_date("2026-01-15") == "2026-01-15"
    assert parse_date("17/05/1990") == "1990-05-17"


def test_license_validation_issues():
    data = parse_page(license_page()).data
    bad = data.model_copy(update={
        "fecha_expedicion": "2027-02-01", "numero_licencia": "AB", "vigencia": "2020-01-01",
        "tipo": "Z", "tiene_qr": False, "tiene_firma": False, "entidad": "JALISCO",
    })
    codes = {issue.code: issue.severity for issue in validate_driver_license(bad, TODAY)}
    assert codes == {
        "fecha_futura": "error", "folio_formato": "warning", "documento_vencido": "error",
        "tipo_formato": "warning", "qr_no_detectado": "warning",
        "entidad_no_soportada": "warning",
    }


def test_plastic_flags_do_not_count_as_data():
    empty = DriverLicenseData(illegible_fields=[], documento="LICENCIA PARA CONDUCIR", entidad="CIUDAD DE MEXICO",
                              numero_licencia=None, tipo=None, vigencia=None, nombre_completo=None, curp=None,
                              fecha_expedicion=None, antiguedad=None, tiene_qr=True, tiene_firma=False)
    assert _filled(empty) == 0 < MIN_DATA_FIELDS


# --------------------------------------------------------------------------- imagen

def card(width: int = 1000, height: int = 1600) -> np.ndarray:
    """Plástico blanco con grecas rosa, morado claro y dorado, y un renglón de texto negro."""
    image = np.full((height, width, 3), 255, np.uint8)
    for i, color in enumerate([(203, 170, 245), (230, 180, 200), (90, 190, 225)]):  # BGR: rosa, lila, dorado
        for x in range(-height, width, 60):
            cv2.line(image, (x + 20 * i, 0), (x + 20 * i + height, height), color, 3)
    cv2.putText(image, "LICENCIA PARA CONDUCIR", (40, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (20, 20, 20), 3)
    return image


def qr_image(size: int = 220) -> np.ndarray:
    code = cv2.QRCodeEncoder.create().encode("prueba")
    code = cv2.resize(code, (size, size), interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(code, cv2.COLOR_GRAY2BGR)


def test_background_pattern_is_whitened_and_text_kept():
    image = card()
    cleaned = suppress_background_pattern(image)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    pattern = (hsv[..., 1] >= 40) & (hsv[..., 2] >= 140)
    assert pattern.mean() > 0.03
    assert cv2.cvtColor(cleaned, cv2.COLOR_BGR2GRAY)[pattern].min() >= 200  # las grecas quedan casi blancas
    text = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) < 60
    assert (cv2.cvtColor(cleaned, cv2.COLOR_BGR2GRAY)[text] < 60).mean() > 0.95


def test_qr_is_found_only_in_its_corner():
    bottom_right, top_left = card(), card()
    bottom_right[1300:1520, 740:960] = qr_image()
    top_left[40:260, 40:260] = qr_image()
    assert detect_qr(bottom_right)
    assert not detect_qr(top_left)
    assert not detect_qr(card())


def test_signature_needs_a_stroke_outside_text_boxes():
    signed = card()
    points = np.array([[60, 1450], [120, 1400], [170, 1480], [240, 1390], [300, 1470], [380, 1420]], np.int32)
    cv2.polylines(signed, [points], False, (30, 30, 30), 4)
    assert detect_signature(signed, [])
    assert not detect_signature(card(), [])
    # Un texto que el OCR sí leyó (su caja se tapa) no cuenta como firma.
    labeled = card()
    cv2.putText(labeled, "FIRMA DEL TITULAR", (60, 1500), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    assert not detect_signature(labeled, [(50, 1465, 420, 1515)])


def test_license_page_with_image_sets_flags():
    image = card()
    image[1300:1520, 740:960] = qr_image()
    cv2.polylines(image, [np.array([[60, 1450], [150, 1390], [240, 1480], [380, 1410]], np.int32)], False, (30, 30, 30), 4)
    data = parse_page(license_page(), image=image).data
    assert data.tiene_qr is True and data.tiene_firma is True
