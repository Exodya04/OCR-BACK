"""Mide cuánto tarda el modo OCR por imagen con los modelos ya cargados.

Uso: python scripts/bench_ocr.py samples/ine.jpg [repeticiones]
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from service import DocumentService  # noqa: E402


async def main(path: str, runs: int) -> None:
    data = Path(path).read_bytes()
    service = DocumentService()
    start = time.perf_counter()
    await service.process(data)
    print(f"Primera (carga de modelos): {time.perf_counter() - start:.1f}s")
    for i in range(runs):
        start = time.perf_counter()
        result = await service.process(data)
        print(f"Corrida {i + 1}: {time.perf_counter() - start:.1f}s → {result.status}")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2))
