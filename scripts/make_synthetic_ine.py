"""Genera una INE ficticia (datos inventados) para probar el flujo OCR sin usar datos reales.

Uso: python scripts/make_synthetic_ine.py samples/ine_sintetica.jpg
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from validators import curp_check_digit  # noqa: E402

CURP17 = "PELJ900517HDFRPN0"
CURP = CURP17 + str(curp_check_digit(CURP17))


def main(output: str) -> None:
    card = np.full((1000, 1580, 3), (235, 225, 215), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_DUPLEX

    def put(text: str, x: int, y: int, scale: float = 1.0, bold: int = 2) -> None:
        cv2.putText(card, text, (x, y), font, scale, (40, 40, 40), bold, cv2.LINE_AA)

    put("MEXICO", 40, 70, 1.4, 3)
    put("INSTITUTO NACIONAL ELECTORAL", 420, 70, 1.3, 3)
    put("CREDENCIAL PARA VOTAR", 420, 130, 1.1)
    cv2.rectangle(card, (60, 220), (430, 700), (160, 160, 160), -1)  # "foto"
    put("NOMBRE", 500, 230, 0.8)
    put("SEXO H", 1250, 230, 0.9)
    put("PEREZ", 500, 280, 1.1)
    put("LOPEZ", 500, 330, 1.1)
    put("JUAN", 500, 380, 1.1)
    put("DOMICILIO", 500, 450, 0.8)
    put("C INSURGENTES SUR 123", 500, 500, 1.0)
    put("COL ROMA 06700", 500, 550, 1.0)
    put("CUAUHTEMOC, CDMX.", 500, 600, 1.0)
    put("CLAVE DE ELECTOR PRLPJN90051709H100", 500, 680, 0.9)
    put(f"CURP {CURP}", 500, 740, 0.9)
    put("ANO DE REGISTRO 2008 00", 1050, 740, 0.8)
    put("FECHA DE NACIMIENTO", 500, 810, 0.8)
    put("17/05/1990", 500, 860, 1.0)
    put("SECCION 1234", 860, 860, 0.9)
    put("VIGENCIA 2023 - 2033", 1150, 860, 0.9)

    # Fondo de mesa alrededor para probar el recorte de perspectiva.
    canvas = np.full((1400, 2000, 3), (90, 110, 130), dtype=np.uint8)
    src = np.float32([[0, 0], [1579, 0], [1579, 999], [0, 999]])
    dst = np.float32([[230, 180], [1790, 230], [1760, 1230], [200, 1190]])
    matrix = cv2.getPerspectiveTransform(src, dst)
    cv2.warpPerspective(card, matrix, (2000, 1400), canvas, borderMode=cv2.BORDER_TRANSPARENT)

    Path(output).parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
    assert ok
    Path(output).write_bytes(encoded.tobytes())
    print(f"Escrita {output} (CURP ficticia {CURP})")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "samples/ine_sintetica.jpg")
