"""Garante que o MIMIC-IV Demo esteja disponível localmente (baixa e valida se faltar)."""

from __future__ import annotations

import hashlib
import urllib.request
import zipfile
from pathlib import Path

from medmonitor.config.settings import MIMIC_DEMO_URL, PathsConfig

_SENTINEL = Path("icu") / "chartevents.csv.gz"


def ensure_dataset(paths: PathsConfig) -> tuple[Path, bool]:
    """Devolve (raiz do dataset, foi_baixado), baixando e verificando o SHA256 se necessário."""
    root = paths.dataset_root
    if (root / _SENTINEL).exists():
        return root, False

    paths.data_dir.mkdir(parents=True, exist_ok=True)
    if not paths.zip_path.exists():
        print(f"   ⬇️  Baixando MIMIC-IV Demo (~16 MB) de {MIMIC_DEMO_URL}")
        urllib.request.urlretrieve(MIMIC_DEMO_URL, paths.zip_path)

    print(f"   📦 Extraindo {paths.zip_path.name}")
    with zipfile.ZipFile(paths.zip_path) as archive:
        archive.extractall(paths.raw_dir)

    _verify_checksums(root)
    return root, True


def _verify_checksums(root: Path) -> None:
    sums_file = root / "SHA256SUMS.txt"
    checked = 0
    for line in sums_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, relative = line.split(maxsplit=1)
        target = root / relative.strip()
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual.lower() != expected.lower():
            raise RuntimeError(f"Checksum inválido para {relative.strip()}")
        checked += 1
    print(f"   🔒 Integridade verificada: {checked} arquivos conferem com o SHA256SUMS")
