"""Baja los PDFs de demo desde sus sitios oficiales y verifica que sean exactamente los esperados.

Uso:
    uv run python -m rag.download          # los guarda en docs/

Los PDFs no se suben al repo: se bajan de la fuente. La huella SHA-256 garantiza que la
evaluación corre siempre sobre los mismos archivos; si un sitio publica otra versión, la
descarga falla en vez de cambiar los resultados sin avisar.
"""

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Doc:
    name: str
    url: str
    sha256: str
    description: str


DOCS = [
    Doc(
        "constitucion.pdf",
        "https://bcn.gob.ar/uploads/ConstitucionArg2023.pdf",
        "91c0c4bae52c3e14a54852e28176848f38c010c0c70ebca47a62b0bcd6424d23",
        "Constitución de la Nación Argentina (Biblioteca del Congreso, 2023)",
    ),
    Doc(
        "ley_24240_defensa_consumidor.pdf",
        "https://faolex.fao.org/docs/pdf/arg199493.pdf",
        "4b3b8b2ba2a4206be2c89bba470a0ada52f90a233d724d9adb2d68bc2f5648e3",
        "Ley 24.240 de Defensa del Consumidor, texto actualizado (InfoLEG, 2020)",
    ),
    Doc(
        "guia_recupero_vacunacion_2024.pdf",
        "https://www.argentina.gob.ar/sites/default/files/2018/02/"
        "guia-rapida-para-el-recupero-de-esquemas-de-vacunacion-en-ninasninos-y-adolescentes-2024.pdf",
        "7ddea556804f5dc8b385aa49672560a231f872e945c65ab5bf13755ce79dfbae",
        "Guía rápida para el recupero de esquemas de vacunación (Ministerio de Salud, 2024)",
    ),
]


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (rag-poc)"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def download_doc(doc: Doc, folder: Path, fetch=_fetch) -> Path:
    """Baja un documento si falta. Si el contenido no coincide con la huella, no guarda nada."""
    target = folder / doc.name
    if target.exists() and sha256_of(target.read_bytes()) == doc.sha256:
        return target  # ya estaba y es el correcto
    data = fetch(doc.url)
    actual = sha256_of(data)
    if actual != doc.sha256:
        raise ValueError(
            f"{doc.name}: el archivo descargado no es el esperado "
            f"(sha256 {actual[:12]}…, se esperaba {doc.sha256[:12]}…). "
            "Puede que el sitio haya publicado otra versión."
        )
    folder.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    partial.write_bytes(data)
    partial.replace(target)  # renombrar es atómico: nunca queda un PDF a medio escribir
    return target


def main() -> None:
    folder = Path("docs")
    for doc in DOCS:
        path = download_doc(doc, folder)
        print(f"ok  {path}  ({doc.description})")


if __name__ == "__main__":
    main()
