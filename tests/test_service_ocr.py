"""Servicio en modo OCR con un motor falso (no carga PaddleOCR)."""

from dataclasses import replace

import cv2
import numpy as np

from config import Settings
from ocr_layout import OcrPage
from service import DocumentService
from test_ocr_parsers import ine_front_page

SETTINGS = Settings(
    api_key=None, model="claude-opus-5-5", effort="medium", max_tokens=16000, refusal_fallback=False,
    blur_threshold=100.0, blur_normalize_max_side=1000, image_max_side=2000, max_upload_bytes=10_000_000,
    extractor_backend="ocr",
)


class FakeEngine:
    def __init__(self, page: OcrPage) -> None:
        self.page = page
        self.calls = 0

    def read(self, image):
        self.calls += 1
        return self.page


def _jpeg(image: np.ndarray) -> bytes:
    return cv2.imencode(".jpg", image)[1].tobytes()


def _sharp_card() -> bytes:
    rng = np.random.default_rng(1)
    img = (rng.integers(0, 2, size=(50, 80)) * 200 + 20).astype(np.uint8)
    img = cv2.resize(img, (1600, 1000), interpolation=cv2.INTER_NEAREST)
    return _jpeg(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))


async def test_ocr_flow_ok():
    engine = FakeEngine(ine_front_page())
    result = await DocumentService(SETTINGS, ocr_engine=engine).process(_sharp_card())
    assert result.backend == "ocr"
    assert result.status == "ok", result.issues
    assert result.data["curp"].startswith("PELJ")


async def test_blurry_image_never_reaches_ocr():
    blurred = cv2.GaussianBlur(cv2.imdecode(np.frombuffer(_sharp_card(), np.uint8), cv2.IMREAD_COLOR), (0, 0), 15)
    engine = FakeEngine(ine_front_page())
    result = await DocumentService(SETTINGS, ocr_engine=engine).process(_jpeg(blurred))
    assert result.status == "rechazado"
    assert engine.calls == 0


def _card_with_glare() -> bytes:
    img = cv2.imdecode(np.frombuffer(_sharp_card(), np.uint8), cv2.IMREAD_COLOR)
    cv2.circle(img, (800, 500), 260, (255, 255, 255), -1)   # mancha de flash
    return _jpeg(img)


async def test_glare_is_rejected_when_it_hides_control_data():
    # La CURP no cuadra con su dígito: el reflejo pudo haberla tapado, así que se pide otra foto.
    engine = FakeEngine(ine_front_page(curp_text="PEGJ900517HDFRRN07"))
    result = await DocumentService(replace(SETTINGS, max_glare_ratio=0.04), ocr_engine=engine).process(_card_with_glare())
    assert result.status == "rechazado"
    assert "Reflejo" in result.message
    assert result.classification.document_type.value == "ine"


async def test_glare_is_tolerated_when_control_data_verifies():
    # Escaneos con fondo o página blanca: el "reflejo" no tapó la CURP, que cuadra con su dígito.
    engine = FakeEngine(ine_front_page())
    result = await DocumentService(replace(SETTINGS, max_glare_ratio=0.04), ocr_engine=engine).process(_card_with_glare())
    assert result.status != "rechazado", result.message
    assert result.quality["glare_tolerated"] is True


class ScaleEngine(FakeEngine):
    """Ampliada a 2400 devuelve una lectura mala; a 1600, la buena."""

    def __init__(self, big: OcrPage, small: OcrPage) -> None:
        super().__init__(small)
        self.big = big
        self.sizes: list[int] = []

    def read(self, image):
        self.calls += 1
        self.sizes.append(max(image.shape[:2]))
        return self.big if self.sizes[-1] > 1600 else self.page


def _small_portrait() -> bytes:
    img = cv2.imdecode(np.frombuffer(_sharp_card(), np.uint8), cv2.IMREAD_COLOR)
    return _jpeg(cv2.resize(cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), (600, 840)))


async def test_small_portrait_is_reread_at_1600_when_control_data_fails():
    # Un pasaporte escaneado de 843 px agrandado a 2400 hacía que el OCR volteara la MRZ.
    engine = ScaleEngine(ine_front_page(curp_text="ILEGIBLE"), ine_front_page())
    result = await DocumentService(SETTINGS, ocr_engine=engine).process(_small_portrait())
    assert engine.sizes == [2400, 1600]
    assert result.data["curp"] and not any(i["code"].startswith("curp_") for i in result.issues)


async def test_no_second_read_when_first_verifies():
    engine = ScaleEngine(ine_front_page(), ine_front_page())
    await DocumentService(SETTINGS, ocr_engine=engine).process(_small_portrait())
    assert engine.sizes == [2400]


async def test_glare_does_not_reject_paper_documents():
    # El papel blanco de un acta se ve como "reflejo"; solo descalifica plásticos y pasaportes.
    from test_birth_certificate import acta_page

    engine = FakeEngine(acta_page())
    result = await DocumentService(replace(SETTINGS, max_glare_ratio=0.04), ocr_engine=engine).process(_card_with_glare())
    assert result.status == "ok", result.issues
    assert result.quality["ok"] is True


async def test_pdf_is_rendered_and_processed():
    from PIL import Image
    import io

    from test_birth_certificate import acta_page

    rng = np.random.default_rng(3)
    page = np.full((1100, 850), 255, np.uint8)
    for _ in range(400):  # "texto": manchas oscuras para que no parezca borrosa
        x, y = rng.integers(40, 800), rng.integers(40, 1050)
        page[y:y + 6, x:x + 30] = 20
    buffer = io.BytesIO()
    Image.fromarray(page).save(buffer, format="PDF")

    engine = FakeEngine(acta_page())
    result = await DocumentService(SETTINGS, ocr_engine=engine).process(buffer.getvalue())
    assert engine.calls == 1
    assert result.status == "ok", result.issues
    assert result.data["primer_apellido"] == "PÉREZ"
    assert result.quality["document_cropped"] is False


async def test_recognized_type_without_data_is_rejected():
    # Credencial lejana en una foto de webcam: se alcanza a leer "INE" pero ningún dato.
    from test_ocr_parsers import box

    page = OcrPage(width=1600, height=1000, lines=[
        box("INSTITUTO NACIONAL ELECTORAL", 700, 450, 200), box("LAPTOP", 100, 100),
        box("TECLADO", 100, 800), box("VENTANA", 1300, 100), box("MESA", 1300, 800),
    ])
    result = await DocumentService(SETTINGS, ocr_engine=FakeEngine(page)).process(_sharp_card())
    assert result.classification.document_type.value == "ine"
    assert result.status == "rechazado"
    assert result.message.startswith("Datos insuficientes")


async def test_low_confidence_becomes_warning():
    engine = FakeEngine(ine_front_page(name_conf=0.3))
    result = await DocumentService(SETTINGS, ocr_engine=engine).process(_sharp_card())
    assert result.status == "con_observaciones"
    assert any(i["code"] == "ocr_baja_confianza" and i["field"] == "nombre" for i in result.issues)
