"""Carátula bancaria con salidas de OCR simuladas. Todos los datos son ficticios (CLABE y RFC inventados
con sus dígitos de control correctos)."""

from datetime import date

from ocr_layout import OcrPage
from ocr_parsers import find_clabe, parse_page
from schemas import BankStatementData, DocumentType
from test_birth_certificate import acta_page
from test_ocr_parsers import box, ine_front_page
from validators import clabe_check_digit, rfc_check_digit, validate_bank_statement


def _clabe(prefix17: str) -> str:
    return prefix17 + str(clabe_check_digit(prefix17))


def _rfc(prefix12: str) -> str:
    return prefix12 + rfc_check_digit(prefix12)


CLABE = _clabe("01218000123456789")    # banco 012, plaza 180, cuenta 01234567890 → cuenta impresa 0123456789
RFC = _rfc("PELJ900517AB")             # JUAN PEREZ LOPEZ
BANK_RFC = _rfc("BAN830831AB")         # RFC (moral) del propio banco
TODAY = date(2025, 1, 1)


def statement_page(clabe: str = CLABE, rfc: str = RFC, credit: bool = False, clabe_spaced: bool = False) -> OcrPage:
    shown = " ".join(clabe[i:i + 4] for i in range(0, 18, 4)) if clabe_spaced else clabe
    lines = [
        box("BBVA", 60, 20, 200),
        box("Estado de Cuenta", 900, 20, 400),
        box(f"BBVA MÉXICO, S.A., INSTITUCIÓN DE BANCA MÚLTIPLE R.F.C. {BANK_RFC}", 60, 60, 1100),
        box("JUAN PÉREZ LÓPEZ", 60, 140, 500),
        box("CALLE FICTICIA 123, COL. CENTRO", 60, 170, 600),
        box("Periodo", 900, 140, 200), box("DEL 01/11/2024 AL 30/11/2024", 1120, 140, 450),
        box("Fecha de Corte", 900, 180, 250), box("30/11/2024", 1170, 180, 200),
        box("No. de Cuenta", 900, 220, 250), box("0123456789", 1170, 220, 250),
        box("Cuenta CLABE", 900, 260, 250), box(shown, 1170, 260, 400),
        box("R.F.C.", 900, 300, 120), box(rfc, 1040, 300, 300),
        box("TARJETA DE CRÉDITO" if credit else "CUENTA DE DÉBITO LIBRETÓN BÁSICO", 60, 360, 600),
        box("Límite de crédito" if credit else "Saldo anterior", 60, 420, 300),
        box("Pago mínimo" if credit else "Depósitos", 60, 460, 300),
    ]
    return OcrPage(width=1600, height=900, lines=lines)


def test_statement_extracts_and_validates():
    parsed = parse_page(statement_page())
    assert parsed.classification.document_type is DocumentType.CARATULA_BANCARIA
    d = parsed.data
    assert (d.banco, d.clabe, d.rfc, d.numero_cuenta) == ("BBVA", CLABE, RFC, "0123456789")
    assert d.titular == "JUAN PEREZ LOPEZ"
    assert (d.tipo_cuenta, d.fecha_documento) == ("debito", "2024-11-30")
    assert validate_bank_statement(d, today=TODAY) == []


def test_bank_own_rfc_is_not_the_holder():
    page = statement_page()
    page = OcrPage(width=page.width, height=page.height, lines=[l for l in page.lines if l.text != RFC])
    d = parse_page(page).data
    assert d.rfc != BANK_RFC
    assert "rfc_no_visible" in {i.code for i in validate_bank_statement(d, today=TODAY)}


def test_clabe_with_spaces_and_ocr_confusions():
    spaced = parse_page(statement_page(clabe_spaced=True)).data
    assert spaced.clabe == CLABE
    misread = CLABE[:5] + "O" + CLABE[6:]  # 0 leído como O
    if CLABE[5] == "0":
        page = statement_page(clabe=misread)
        assert find_clabe(page)[0] == CLABE


def test_wrong_clabe_digit_is_an_error():
    bad = CLABE[:17] + str((int(CLABE[17]) + 1) % 10)
    d = parse_page(statement_page(clabe=bad)).data
    assert d.clabe == bad
    assert "clabe_digito_control" in {i.code for i in validate_bank_statement(d, today=TODAY)}


def test_credit_card_is_rejected_as_not_debit():
    d = parse_page(statement_page(credit=True)).data
    assert d.tipo_cuenta == "credito"
    issues = {i.code: i.severity for i in validate_bank_statement(d, today=TODAY)}
    assert issues["cuenta_no_debito"] == "error"


def test_other_documents_are_not_bank_statements():
    assert parse_page(ine_front_page()).classification.document_type is DocumentType.INE
    assert parse_page(acta_page()).classification.document_type is DocumentType.ACTA_NACIMIENTO


def test_validation_rules():
    base = parse_page(statement_page()).data.model_dump()

    def codes(**changes) -> dict[str, str]:
        return {i.code: i.severity for i in validate_bank_statement(BankStatementData(**{**base, **changes}), today=TODAY)}

    assert codes(clabe=None)["clabe_no_visible"] == "error"
    assert codes(banco="BANORTE")["banco_vs_clabe"] == "warning"
    assert codes(numero_cuenta="9999999999")["cuenta_vs_clabe"] == "warning"
    assert codes(rfc="PELJ9005")["rfc_formato"] == "error"
    assert codes(rfc=RFC[:-1] + ("0" if RFC[-1] != "0" else "1"))["rfc_digito_verificador"] == "warning"
    assert codes(rfc=_rfc("GOMA520210AB"))["rfc_vs_titular"] == "warning"
    assert codes(titular="PEREZ LOPEZ JUAN") == {}  # apellidos primero también cuadra
    assert codes(rfc="XAXX010101000")["rfc_generico"] == "warning"
    assert codes(rfc=_rfc("ABC010101AB"))["rfc_persona_moral"] == "warning"
    assert codes(tipo_cuenta=None)["tipo_cuenta_no_identificado"] == "warning"
    assert codes(fecha_documento="2026-01-01")["fecha_futura"] == "error"


def test_bank_name_in_header_is_not_the_holder():
    lines = [
        box("BANCO DEMO", 60, 20, 300),
        box(f"BANCO DEMO, S.A., INSTITUCIÓN DE BANCA MÚLTIPLE R.F.C. {BANK_RFC}", 60, 60, 1100),
        box("Estado de Cuenta", 900, 20, 400),
        box("JUAN PÉREZ LÓPEZ", 60, 140, 500), box("CALLE FICTICIA 123, COL. CENTRO", 60, 170, 600),
        box("Cuenta CLABE", 900, 260, 250), box(CLABE, 1170, 260, 400),
        box("R.F.C.", 900, 300, 120), box(RFC, 1040, 300, 300),
    ]
    d = parse_page(OcrPage(width=1600, height=900, lines=lines)).data
    assert (d.titular, d.rfc, d.clabe) == ("JUAN PEREZ LOPEZ", RFC, CLABE)
