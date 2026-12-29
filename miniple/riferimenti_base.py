"""Prepara i riferimenti condivisi per il fine-tuning."""

from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from data.scripts.prepara_split import SHA_TOKENIZER

REPOSITORY = "https://github.com/spindro/miniple-challenge"
RELEASE = "v1.1.0"
REVISIONE = "9d61d150b88e394cb5d67ce49965136ca7e7f387"
SHA_BASE = "957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898"
TOKENIZER = Path("baselines/validation/tokenizer.json")
BASE = "final_l3_mix.pt"
RADICE = Path(__file__).resolve().parents[1]


def sha_file(percorso):
    """Calcola lo SHA-256 leggendo il file a blocchi."""
    digest = sha256()
    with percorso.open("rb") as file:
        for blocco in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(blocco)
    return digest.hexdigest()


def verifica_sorgente(sorgente):
    """Verifica revisione e codice ufficiale usato per costruire MiniPLE."""
    git = ["git", "-C", str(sorgente)]
    revisione = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    modifiche = subprocess.check_output(
        [*git, "status", "--porcelain", "--", "model.py", "attention_sinks.py", str(TOKENIZER)],
        text=True,
    )
    if revisione != REVISIONE or modifiche:
        raise ValueError(f"Serve il sorgente MiniPLE {RELEASE} ({REVISIONE}) senza modifiche.")


def prepara_condivisi(radice, sorgente):
    """Salva i riferimenti in locale, scaricando il Base se manca."""
    verifica_sorgente(sorgente)
    spazio = radice / "condivisi"
    spazio.mkdir(parents=True, exist_ok=True)
    tokenizer = (sorgente / TOKENIZER).read_bytes()
    if sha256(tokenizer).hexdigest() != SHA_TOKENIZER:
        raise ValueError("Lo SHA-256 del tokenizer non coincide con la release ufficiale.")

    percorso = spazio / "tokenizer.json"
    if percorso.exists():
        if percorso.read_bytes() != tokenizer:
            raise ValueError(f"{percorso} differisce dalla versione locale.")
    else:
        temporaneo = percorso.with_suffix(".tmp")
        temporaneo.write_bytes(tokenizer)
        temporaneo.replace(percorso)

    base = spazio / BASE
    if base.exists():
        if sha_file(base) != SHA_BASE:
            raise ValueError(f"Lo SHA-256 di {base} non coincide con il Base 50B ufficiale.")
        return

    url = f"{REPOSITORY}/releases/download/{RELEASE}/miniple-50b.pt"
    print("Scarico il checkpoint Base 50B nella cartella condivisa.", flush=True)
    with TemporaryDirectory(dir=spazio) as cartella:
        temporaneo = Path(cartella) / BASE
        with urlopen(url, timeout=60) as risposta, temporaneo.open("wb") as file:
            shutil.copyfileobj(risposta, file, length=1024 * 1024)
        if sha_file(temporaneo) != SHA_BASE:
            raise ValueError("Lo SHA-256 del checkpoint scaricato non coincide con la release.")
        temporaneo.replace(base)
