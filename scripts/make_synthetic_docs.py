"""Genera un acta de nacimiento (PNG y PDF), un acta de defunción (PNG y PDF), una carátula bancaria
y un pasaporte ficticios para probar el flujo OCR.

Todos los datos son inventados. Uso:
    python scripts/make_synthetic_docs.py samples
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from validators import clabe_check_digit, curp_check_digit, mrz_check_digit, rfc_check_digit  # noqa: E402

FONT = cv2.FONT_HERSHEY_DUPLEX


def _curp(prefix17: str) -> str:
    return prefix17 + str(curp_check_digit(prefix17))


def _put(img: np.ndarray, text: str, x: int, y: int, scale: float = 0.9, bold: int = 2) -> None:
    cv2.putText(img, text, (x, y), FONT, scale, (30, 30, 30), bold, cv2.LINE_AA)


def make_acta(out_dir: Path) -> None:
    page = np.full((2200, 1700, 3), 255, np.uint8)
    rows = [
        (90, [("ESTADOS UNIDOS MEXICANOS", 80, 1.0), ("IDENTIFICADOR ELECTRONICO", 1150, 0.7)]),
        (130, [("09002001201700123", 1150, 0.8)]),
        (200, [("ACTA DE NACIMIENTO", 560, 1.4)]),
        (300, [("Entidad de Registro", 80, 0.7), ("Municipio de Registro", 520, 0.7), ("Oficialia", 960, 0.7),
               ("Fecha de Registro", 1260, 0.7)]),
        (345, [("CIUDAD DE MEXICO", 80, 0.8), ("CUAUHTEMOC", 520, 0.8), ("0001", 960, 0.8), ("05/06/1990", 1260, 0.8)]),
        (430, [("Libro", 80, 0.7), ("Numero de Acta", 520, 0.7)]),
        (475, [("0012", 80, 0.8), ("00345", 520, 0.8)]),
        (580, [("DATOS DE LA PERSONA REGISTRADA", 80, 0.9)]),
        (660, [("Nombre(s):", 80, 0.7), ("Primer Apellido:", 620, 0.7), ("Segundo Apellido:", 1160, 0.7)]),
        (705, [("JUAN", 80, 0.9), ("PEREZ", 620, 0.9), ("LOPEZ", 1160, 0.9)]),
        (800, [("Sexo:", 80, 0.7), ("Fecha de Nacimiento:", 620, 0.7), ("Lugar de Nacimiento:", 1160, 0.7)]),
        (845, [("HOMBRE", 80, 0.9), ("17/05/1990", 620, 0.9), ("CUAUHTEMOC, CDMX", 1160, 0.9)]),
        (940, [("Clave Unica de Registro de Poblacion", 80, 0.7)]),
        (985, [(_curp("PELJ900517HDFRPN0"), 80, 0.9)]),
        (1100, [("DATOS DE FILIACION DE LA PERSONA REGISTRADA", 80, 0.9)]),
        (1180, [("PADRE", 80, 0.9)]),
        (1250, [("Nombre(s):", 80, 0.7), ("Primer Apellido:", 620, 0.7), ("Segundo Apellido:", 1160, 0.7)]),
        (1295, [("JOSE LUIS", 80, 0.9), ("PEREZ", 620, 0.9), ("GARCIA", 1160, 0.9)]),
        (1380, [("Nacionalidad:", 80, 0.7), ("CURP:", 620, 0.7)]),
        (1425, [("MEXICANA", 80, 0.9), (_curp("PEGL600304HDFRRS0"), 620, 0.9)]),
        (1530, [("MADRE", 80, 0.9)]),
        (1600, [("Nombre(s):", 80, 0.7), ("Primer Apellido:", 620, 0.7), ("Segundo Apellido:", 1160, 0.7)]),
        (1645, [("MARIA", 80, 0.9), ("LOPEZ", 620, 0.9), ("MARTINEZ", 1160, 0.9)]),
        (1730, [("Nacionalidad:", 80, 0.7), ("CURP:", 620, 0.7)]),
        (1775, [("MEXICANA", 80, 0.9), (_curp("LOMM620821MDFPRR0"), 620, 0.9)]),
        (1900, [("ANOTACIONES MARGINALES", 80, 0.8)]),
    ]
    for y, items in rows:
        for text, x, scale in items:
            _put(page, text, x, y, scale, 2 if scale >= 0.8 else 1)
    cv2.imwrite(str(out_dir / "acta_sintetica.png"), page)
    Image.fromarray(cv2.cvtColor(page, cv2.COLOR_BGR2RGB)).save(out_dir / "acta_sintetica.pdf", resolution=200)


def make_death_certificate(out_dir: Path) -> None:
    page = np.full((2200, 1700, 3), 255, np.uint8)
    rows = [
        (90, [("ESTADOS UNIDOS MEXICANOS", 80, 1.0), ("IDENTIFICADOR ELECTRONICO", 1150, 0.7)]),
        (130, [("09002001202400456", 1150, 0.8)]),
        (200, [("ACTA DE DEFUNCION", 580, 1.4)]),
        (300, [("Entidad de Registro", 80, 0.7), ("Municipio de Registro", 520, 0.7), ("Oficialia", 960, 0.7),
               ("Fecha de Registro", 1260, 0.7)]),
        (345, [("CIUDAD DE MEXICO", 80, 0.8), ("CUAUHTEMOC", 520, 0.8), ("0003", 960, 0.8), ("12/03/2024", 1260, 0.8)]),
        (430, [("Libro", 80, 0.7), ("Numero de Acta", 520, 0.7)]),
        (475, [("0002", 80, 0.8), ("00789", 520, 0.8)]),
        (580, [("DATOS DE LA PERSONA FALLECIDA", 80, 0.9)]),
        (660, [("Nombre(s):", 80, 0.7), ("Primer Apellido:", 620, 0.7), ("Segundo Apellido:", 1160, 0.7)]),
        (705, [("JUAN", 80, 0.9), ("PEREZ", 620, 0.9), ("LOPEZ", 1160, 0.9)]),
        (800, [("Sexo:", 80, 0.7), ("Edad:", 620, 0.7), ("Estado Civil:", 1160, 0.7)]),
        (845, [("HOMBRE", 80, 0.9), ("73 ANOS", 620, 0.9), ("CASADO", 1160, 0.9)]),
        (940, [("Nacionalidad:", 80, 0.7), ("Clave Unica de Registro de Poblacion", 620, 0.7)]),
        (985, [("MEXICANA", 80, 0.9), (_curp("PELJ500517HDFRPN0"), 620, 0.9)]),
        (1100, [("DATOS DE LA DEFUNCION", 80, 0.9)]),
        (1180, [("Fecha de Defuncion:", 80, 0.7), ("Lugar de Defuncion:", 620, 0.7)]),
        (1225, [("10/03/2024", 80, 0.9), ("CUAUHTEMOC, CDMX", 620, 0.9)]),
        (1310, [("Folio del Certificado de Defuncion:", 80, 0.7)]),
        (1355, [("240123456", 80, 0.9)]),
        (1460, [("DATOS DEL CONYUGE", 80, 0.9)]),
        (1530, [("Nombre(s):", 80, 0.7), ("Primer Apellido:", 620, 0.7), ("Segundo Apellido:", 1160, 0.7)]),
        (1575, [("ANA", 80, 0.9), ("GOMEZ", 620, 0.9), ("MARTINEZ", 1160, 0.9)]),
        (1680, [("DATOS DEL DECLARANTE", 80, 0.9)]),
        (1750, [("Nombre(s):", 80, 0.7), ("Primer Apellido:", 620, 0.7), ("Segundo Apellido:", 1160, 0.7)]),
        (1795, [("LUIS", 80, 0.9), ("PEREZ", 620, 0.9), ("GOMEZ", 1160, 0.9)]),
        (1880, [("Parentesco:", 80, 0.7)]),
        (1925, [("HIJO", 80, 0.9)]),
        (2050, [("ANOTACIONES MARGINALES", 80, 0.8)]),
    ]
    for y, items in rows:
        for text, x, scale in items:
            _put(page, text, x, y, scale, 2 if scale >= 0.8 else 1)
    cv2.imwrite(str(out_dir / "acta_defuncion_sintetica.png"), page)
    Image.fromarray(cv2.cvtColor(page, cv2.COLOR_BGR2RGB)).save(out_dir / "acta_defuncion_sintetica.pdf", resolution=200)


def make_bank_statement(out_dir: Path) -> None:
    """Carátula de un banco inventado ("BANCO DEMO"); la CLABE usa el código 012 para que cuadre."""
    clabe17, rfc12 = "01218000123456789", "PELJ900517AB"
    clabe = clabe17 + str(clabe_check_digit(clabe17))
    page = np.full((2200, 1700, 3), 255, np.uint8)
    rows = [
        (90, [("BANCO DEMO", 80, 1.3), ("ESTADO DE CUENTA", 1100, 0.9)]),
        (140, [("BANCO DEMO, S.A., INSTITUCION DE BANCA MULTIPLE  R.F.C. BDE830831AB" + rfc_check_digit("BDE830831AB"), 80, 0.6)]),
        (260, [("JUAN PEREZ LOPEZ", 80, 0.9), ("Periodo", 1000, 0.7)]),
        (300, [("CALLE FICTICIA 123, COL. CENTRO", 80, 0.8), ("DEL 01/11/2024 AL 30/11/2024", 1000, 0.8)]),
        (340, [("CUAUHTEMOC, CDMX, C.P. 06000", 80, 0.8)]),
        (420, [("No. de Cuenta", 1000, 0.7)]),
        (460, [("0123456789", 1000, 0.9)]),
        (540, [("Cuenta CLABE", 1000, 0.7)]),
        (580, [(clabe, 1000, 0.9)]),
        (660, [("R.F.C.", 1000, 0.7)]),
        (700, [(rfc12 + rfc_check_digit(rfc12), 1000, 0.9)]),
        (820, [("CUENTA DE DEBITO", 80, 0.9)]),
        (900, [("Saldo anterior", 80, 0.7), ("Depositos", 620, 0.7), ("Retiros", 1160, 0.7)]),
        (945, [("$1,000.00", 80, 0.8), ("$500.00", 620, 0.8), ("$200.00", 1160, 0.8)]),
    ]
    for y, items in rows:
        for text, x, scale in items:
            _put(page, text, x, y, scale, 2 if scale >= 0.8 else 1)
    cv2.imwrite(str(out_dir / "caratula_sintetica.png"), page)
    Image.fromarray(cv2.cvtColor(page, cv2.COLOR_BGR2RGB)).save(out_dir / "caratula_sintetica.pdf", resolution=200)


def make_passport(out_dir: Path) -> None:
    curp = _curp("PELJ900517HDFRPN0")
    number, birth, expiry, personal = "G12345678", "900517", "300101", curp[:14]
    line1 = "P<MEXPEREZ<LOPEZ<<JUAN".ljust(44, "<")
    body = (number + str(mrz_check_digit(number)) + "MEX" + birth + str(mrz_check_digit(birth)) + "M"
            + expiry + str(mrz_check_digit(expiry)) + personal + str(mrz_check_digit(personal)))
    line2 = body + str(mrz_check_digit(body[0:10] + body[13:20] + body[21:43]))

    page = np.full((1100, 1560, 3), (225, 232, 238), np.uint8)
    cv2.rectangle(page, (60, 180), (430, 660), (170, 170, 170), -1)  # "foto"
    _put(page, "ESTADOS UNIDOS MEXICANOS", 480, 70, 1.0)
    _put(page, "PASAPORTE / PASSPORT", 480, 120, 0.9)
    texts = [
        ("No. de pasaporte / Passport No.", 1100, 170, 0.6), (number, 1100, 205, 0.9),
        ("Apellidos / Surname", 480, 190, 0.6), ("PEREZ LOPEZ", 480, 225, 0.9),
        ("Nombres / Given names", 480, 275, 0.6), ("JUAN", 480, 310, 0.9),
        ("Nacionalidad / Nationality", 480, 360, 0.6), ("MEXICANA", 480, 395, 0.9),
        ("Fecha de nacimiento / Date of birth", 480, 445, 0.6), ("17 MAY/MAY 1990", 480, 480, 0.9),
        ("CURP", 1100, 445, 0.6), (curp, 1100, 480, 0.8),
        ("Lugar de nacimiento / Place of birth", 480, 530, 0.6), ("CIUDAD DE MEXICO", 480, 565, 0.9),
        ("Fecha de expedicion / Date of issue", 480, 615, 0.6), ("01 ENE/JAN 2024", 480, 650, 0.9),
        ("Fecha de caducidad / Date of expiry", 480, 700, 0.6), ("01 ENE/JAN 2030", 480, 735, 0.9),
        ("Autoridad / Authority", 480, 785, 0.6), ("SRE", 480, 820, 0.9),
    ]
    for text, x, y, scale in texts:
        _put(page, text, x, y, scale, 2 if scale >= 0.8 else 1)
    cv2.putText(page, line1, (50, 960), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(page, line2, (50, 1030), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.imwrite(str(out_dir / "pasaporte_sintetico.jpg"), page, [cv2.IMWRITE_JPEG_QUALITY, 92])


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "samples")
    out.mkdir(parents=True, exist_ok=True)
    make_acta(out)
    make_death_certificate(out)
    make_bank_statement(out)
    make_passport(out)
    print(f"Escritos acta_sintetica, acta_defuncion_sintetica y caratula_sintetica (.png/.pdf) y pasaporte_sintetico.jpg en {out}")
