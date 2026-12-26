"""Faux fichiers pour les clips des tests."""
import tempfile
from pathlib import Path


def clip_file() -> str:
    """Un fichier jetable par clip. Jamais `__file__` : le ménage (maintenance.cleanup) efface les fichiers des vieux
    clips, et le 24/12 il avait effacé test_gta6.py et test_publish_errors.py du dépôt."""
    with tempfile.NamedTemporaryFile(prefix="clip_", suffix=".mp4", delete=False) as f:
        f.write(b"clip")
    return str(Path(f.name))
