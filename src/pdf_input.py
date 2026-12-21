"""Entrada en PDF: se convierte la primera página en imagen para el resto del flujo.

Las actas de nacimiento suelen llegar como el PDF que se descarga del portal del gobierno;
el OCR, la revisión de nitidez y el modo Claude trabajan con imágenes, así que se rasteriza
aquí, una sola vez, antes de todo lo demás.
"""

from __future__ import annotations

import io

PDF_MAGIC = b"%PDF"


def is_pdf(data: bytes) -> bool:
    return data[:1024].lstrip().startswith(PDF_MAGIC)


def pdf_first_page_to_png(data: bytes, *, long_side: int = 2400) -> bytes:
    """Rasteriza la primera página a PNG, con `long_side` píxeles en su lado mayor."""
    import pypdfium2 as pdfium  # se importa aquí: solo hace falta si llega un PDF

    try:
        document = pdfium.PdfDocument(data)
    except pdfium.PdfiumError as exc:
        raise ValueError("No se pudo abrir el PDF (dañado o protegido con contraseña).") from exc
    try:
        if len(document) == 0:
            raise ValueError("El PDF no tiene páginas.")
        page = document[0]
        width, height = page.get_size()  # en puntos (1/72")
        bitmap = page.render(scale=long_side / max(width, height))
        image = bitmap.to_pil().convert("RGB")
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue()
    finally:
        document.close()
