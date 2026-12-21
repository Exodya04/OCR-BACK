import cv2
import numpy as np
import pytest

from blur_check import check_blur


def _sharp_image() -> np.ndarray:
    """Tablero de ajedrez con texto: muchos bordes duros."""
    rng = np.random.default_rng(0)
    img = (rng.integers(0, 2, size=(40, 60)) * 255).astype(np.uint8)
    img = cv2.resize(img, (1200, 800), interpolation=cv2.INTER_NEAREST)
    cv2.putText(img, "IDMEX 1234567890", (50, 400), cv2.FONT_HERSHEY_SIMPLEX, 3, 127, 6)
    return img


def test_sharp_image_passes():
    result = check_blur(_sharp_image())
    assert result.is_blurry is False
    assert result.laplacian_variance > result.threshold


def test_blurred_image_is_rejected():
    blurred = cv2.GaussianBlur(_sharp_image(), (0, 0), sigmaX=12)
    result = check_blur(blurred)
    assert result.is_blurry is True
    assert "umbral" in result.reason


def test_uniform_image_is_rejected():
    result = check_blur(np.full((600, 800), 30, dtype=np.uint8))
    assert result.is_blurry is True
    assert "uniforme" in result.reason


def test_accepts_encoded_bytes():
    ok, encoded = cv2.imencode(".jpg", _sharp_image())
    assert ok
    assert check_blur(encoded.tobytes()).is_blurry is False


def test_invalid_bytes_raise():
    with pytest.raises(ValueError):
        check_blur(b"no soy una imagen")
