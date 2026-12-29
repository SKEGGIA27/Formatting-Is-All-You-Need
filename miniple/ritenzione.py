"""Valuta la ritenzione zero-shot con la suite ufficiale della Traccia E."""

from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from miniple import addestramento_sft, preparazione_sft, riferimenti_base

METRICHE = {"hellaswag": "acc_norm", "piqa": "acc", "arc_easy": "acc", "arc_challenge": "acc_norm"}
CASI = {"hellaswag": 10042, "piqa": 1838, "arc_easy": 2376, "arc_challenge": 1172}


@contextmanager
def adatta_checkpoint(checkpoint, passo):
    """Fornisce al valutatore il metadato step richiesto, lasciando intatti i pesi."""
    if passo is None:
        yield checkpoint
        return

    import torch

    with TemporaryDirectory() as cartella:
        copia = Path(cartella) / "sft.pt"
        stato = torch.load(checkpoint, map_location="cpu", weights_only=True)
        stato["step"] = passo - 1
        torch.save(stato, copia)
        del stato
        yield copia


def valuta(radice, sorgente, pesi, passi):
    """Applica la suite completa a ogni checkpoint, verificando gli esiti alla ripresa."""
    cartella = radice / "valutazioni/ritenzione"
    cartella.mkdir(parents=True, exist_ok=True)
    riepilogo = {}
    for nome, (checkpoint, impronta) in pesi.items():
        if riferimenti_base.sha_file(checkpoint) != impronta:
            raise ValueError(f"Checkpoint {nome} non valido.")
        file = cartella / f"{nome}.json"
        if not file.exists():
            tmp = file.with_suffix(".tmp")
            with adatta_checkpoint(checkpoint, passi[nome]) as pesi_eval:
                subprocess.run(
                    [
                        sys.executable,
                        str(sorgente / "scripts/evaluate.py"),
                        "--checkpoint",
                        str(pesi_eval),
                        "--data-dir",
                        str(radice / "condivisi"),
                        "--out",
                        str(tmp),
                        "--batch-size",
                        "8",
                    ],
                    check=True,
                )
            esiti = preparazione_sft.leggi_json(tmp)
            esiti.update(checkpoint=str(checkpoint), sha256_checkpoint=impronta, batch_size=8)
            addestramento_sft.scrivi_json(file, esiti)
            tmp.unlink(missing_ok=True)
        esiti = preparazione_sft.leggi_json(file)
        if (
            esiti["truncated_requests"]
            or not esiti["zero_shot"]
            or esiti["limit"] is not None
            or esiti["sha256_checkpoint"] != impronta
            or esiti["batch_size"] != 8
        ):
            raise ValueError("Protocollo di ritenzione inatteso.")
        for compito, totale in CASI.items():
            if esiti["results"][compito]["sample_len"] != totale:
                raise ValueError(f"Valutazione incompleta per {nome} su {compito}.")
        riepilogo[nome] = {
            compito: esiti["results"][compito][f"{metrica},none"]
            for compito, metrica in METRICHE.items()
        }
    addestramento_sft.scrivi_json(cartella / "riepilogo.json", riepilogo)
    return riepilogo
