"""Data cards: a hashed provenance record for every input file, so results can be tied to exact data."""
import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class DataCard:
    id: str
    file: str
    name: str
    url: str
    retrieved_utc: str
    frequency: str
    units: str
    licence: str
    caveats: str = ""


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def card(c: DataCard, root="."):
    """Return the card as a dict with the file's SHA-256 added."""
    d = asdict(c)
    d["sha256"] = sha256(Path(root) / c.file)
    return d


def snapshot_id(cards, extra=""):
    """A short id for a set of input files: changes if any file or setting changes."""
    basis = "|".join(f"{c['id']}:{c['sha256']}" for c in cards) + "|" + extra
    return hashlib.sha256(basis.encode()).hexdigest()[:16]
