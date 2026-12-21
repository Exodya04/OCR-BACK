"""Procesa una imagen con el servicio (sin levantar la API) e imprime el JSON resultante.

Uso: python scripts/run_local.py samples/ine.jpg
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from service import DocumentService  # noqa: E402


async def main(path: str) -> None:
    result = await DocumentService().process(Path(path).read_bytes())
    print(json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Uso: python scripts/run_local.py <imagen>")
    asyncio.run(main(sys.argv[1]))
