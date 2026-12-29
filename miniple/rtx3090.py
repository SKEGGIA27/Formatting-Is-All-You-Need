"""Addestra e valuta Smol v3 e Formats v4 su una RTX 3090."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.request import urlopen

from data.scripts import analizza_ifeval_sft, preparazione_dati

from miniple import addestramento_sft, riferimenti_base, ritenzione, stadi_sft
from miniple import valutazione_ifeval as ifeval
from miniple.preparazione_sft import leggi_json
from miniple.riferimenti_base import RADICE, SHA_BASE, sha_file

STADI = ("smol-v3", "formati-v4")
USCITA = RADICE / "analisi/rtx3090"
CORSO = RADICE / "analisi/miniple-challenge"
BENCHMARK = RADICE / "analisi/ifeval"
FILE_IFEVAL = {
    "evaluation_lib.py": "35decc06000718487f44d7deafa6d3f48a8ec0886281edf40162c0265b7d248c",
    "instructions.py": "60e086f5342a03ce8e18b64bbcccf86308f523c08aa826707a562150a52f3edf",
    "instructions_registry.py": "ec92d72c264f6d906978613085db262356174300370a3fffe6fefd5969ce9cfc",
    "instructions_util.py": "a73797261eee5bf447e279d82a2b700b1bdd3cb1193412dbab1270a85832bc6b",
    "data/input_data.jsonl": ifeval.SHA_PROMPT,
}


def verifica_protocollo():
    """Confronta dati e configurazioni con le schede della run RTX 3090."""
    archivio = RADICE / "reports/rtx3090"
    protocollo = leggi_json(archivio / "valutazioni/ifeval-01/run.json")["configurazione"]
    for stadio in STADI:
        dati = RADICE / "data" / stadio
        riferimento = archivio / stadio
        manifest = leggi_json(dati / "dati.json")
        impronte = manifest["sha256"]
        for split in ("train", "dev", "test"):
            nome = f"{split}.jsonl"
            if sha_file(dati / nome) != impronte[nome]:
                raise ValueError(f"Impronta errata per {stadio}/{nome}")
        test = leggi_json(riferimento / "valutazioni/test/confronto.json")
        if impronte["test.jsonl"] != test["sha256_test"]:
            raise ValueError(f"Test diverso dalla run RTX 3090 per {stadio}")
        train = preparazione_dati.righe_jsonl(dati / "train.jsonl")
        dev = preparazione_dati.righe_jsonl(dati / "dev.jsonl")
        for fase in ("prova", "finale"):
            run = leggi_json(riferimento / "esecuzioni" / fase / "run.json")
            attesa = run["configurazione"]
            # GPU, sorgenti e pesi v3 vengono registrati di nuovo durante la run effettiva.
            iniziale = attesa.get("sha256_iniziale", SHA_BASE)
            attuale = stadi_sft.configurazione(
                fase,
                train,
                dev,
                impronte["train.jsonl"],
                impronte["dev.jsonl"],
                iniziale,
                attesa["sha256_sorgenti"],
                "2.8.0+cu128",
                attesa["gpu"],
            )
            if attuale != attesa:
                raise ValueError(f"Configurazione diversa dalla run RTX 3090 per {stadio}/{fase}")
        valori = {
            "sha256_prompt": ifeval.SHA_PROMPT,
            "revisione_ifeval": ifeval.REVISIONE,
            "revisione_miniple": riferimenti_base.REVISIONE,
            "template": ifeval.TEMPLATE,
            "sha256_tokenizer": manifest["sha256_tokenizer"],
            "contesto": ifeval.CONTESTO,
            "max_nuovi_token": ifeval.LIMITE_GENERAZIONE,
            "stop": list(ifeval.TERMINATORI),
            "seed": ifeval.SEED,
            "ricampionamenti_bootstrap": ifeval.RICAMPIONAMENTI,
            "precisione": "BF16",
            "decodifica": "greedy",
        }
        if any(protocollo[k] != v for k, v in valori.items()):
            raise ValueError(f"Protocollo IFEval diverso dalla run RTX 3090 per {stadio}")
        print(f"{stadio}: manifest, pilot, training e protocollo IFEval verificati.")


def prepara_ifeval(cartella):
    """Scarica e verifica i cinque file della revisione IFEval fissata."""
    origine = (
        f"https://raw.githubusercontent.com/google-research/google-research/{ifeval.REVISIONE}"
    )
    for nome, sha in FILE_IFEVAL.items():
        relativo = f"instruction_following_eval/{nome}"
        file = cartella / relativo
        if not file.exists():
            file.parent.mkdir(parents=True, exist_ok=True)
            tmp = file.with_suffix(".tmp")
            with urlopen(f"{origine}/{relativo}", timeout=60) as risposta:
                tmp.write_bytes(risposta.read())
            if sha_file(tmp) != sha:
                raise ValueError(f"Download IFEval non valido per {nome}")
            tmp.replace(file)
        if sha_file(file) != sha:
            raise ValueError(f"File IFEval modificato: {nome}")


def prepara_macchina():
    """Controlla hardware, fonti e dipendenze prima di impegnare la GPU."""
    import torch

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA GeForce RTX 3090":
        raise RuntimeError("Serve una sola NVIDIA GeForce RTX 3090 visibile.")
    if str(torch.__version__) != "2.8.0+cu128" or not torch.cuda.is_bf16_supported(
        including_emulation=False
    ):
        raise RuntimeError("Servono PyTorch 2.8.0+cu128 e BF16 nativo.")
    gpu = torch.cuda.get_device_properties(0)
    if gpu.total_memory < 23 * 1024**3:
        raise RuntimeError("Memoria video inferiore a quella attesa per la RTX 3090.")
    if not CORSO.exists():
        with TemporaryDirectory(dir=CORSO.parent) as tmp:
            destinazione = Path(tmp) / "corso"
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--depth",
                    "1",
                    "--branch",
                    riferimenti_base.RELEASE,
                    riferimenti_base.REPOSITORY,
                    str(destinazione),
                ],
                check=True,
            )
            riferimenti_base.verifica_sorgente(destinazione)
            destinazione.rename(CORSO)
    riferimenti_base.verifica_sorgente(CORSO)
    subprocess.run(
        [
            "git",
            "-C",
            str(CORSO),
            "diff",
            "--exit-code",
            "HEAD",
            "--",
            "inference.py",
            "tokenizer_utils.py",
            "scripts/evaluate.py",
        ],
        check=True,
    )
    prepara_ifeval(BENCHMARK)
    sys.path[:0] = [str(CORSO), str(BENCHMARK)]
    from attention_sinks import FLASH_ATTN_AVAILABLE
    from instruction_following_eval import evaluation_lib
    from nltk.tokenize import sent_tokenize

    if not FLASH_ATTN_AVAILABLE or not sent_tokenize("Hello."):
        raise RuntimeError("Controllare FlashAttention e i dati NLTK.")
    prompt = BENCHMARK / "instruction_following_eval/data/input_data.jsonl"
    if len(evaluation_lib.read_prompt_list(str(prompt))) != ifeval.NUMERO_PROMPT:
        raise ValueError("Numero di prompt IFEval inatteso.")
    subprocess.run([sys.executable, str(CORSO / "scripts/evaluate.py"), "--help"], check=True)
    riferimenti_base.prepara_condivisi(USCITA, CORSO)
    print(
        f"GPU pronta: {gpu.name}, {gpu.total_memory / 1024**3:.1f} GiB, Torch {torch.__version__}"
    )


def versione_codice():
    """Registra la revisione Git e le impronte dei sorgenti eseguiti."""
    commit = subprocess.run(
        ["git", "-C", str(RADICE), "rev-parse", "--verify", "--quiet", "HEAD"],
        capture_output=True, text=True, check=False,
    ).stdout.strip() or "senza commit"
    sorgenti = {}
    for cartella in ("miniple", "data/scripts"):
        for file in sorted((RADICE / cartella).glob("*.py")):
            sorgenti[str(file.relative_to(RADICE))] = sha_file(file)
    for nome in ("avvia_3090.sh", "requirements-3090.txt"):
        sorgenti[nome] = sha_file(RADICE / nome)
    return {"commit": commit, "comando": "bash avvia_3090.sh", "sha256_sorgenti": sorgenti}


def checkpoint_scelto(cartella):
    """Rilegge la scelta sul dev e verifica i pesi anche se vince la prima epoca."""
    scheda = leggi_json(cartella / "valutazioni/dev/selezione.json")
    if not scheda["scelto"]:
        raise RuntimeError(scheda["motivo"])
    file = cartella / scheda["checkpoint"]
    if sha_file(file) != scheda["sha256"]:
        raise ValueError(f"Impronta errata per il checkpoint selezionato in {cartella}")
    return (file, scheda["sha256"]), scheda["passo"]


def addestra_stadi(radice, base, versione):
    """Esegue i pilot isolati e passa a ogni training i pesi iniziali verificati."""
    pesi = {"base": base}
    passi = {"base": None}
    iniziale = base
    for stadio in STADI:
        cartella = radice / stadio
        cartella.mkdir(exist_ok=True)
        condivisi = cartella / "condivisi"
        if not condivisi.exists():
            condivisi.symlink_to("../condivisi", target_is_directory=True)
        dati = RADICE / "data" / stadio
        print(f"{stadio}: pilot dai pesi {iniziale[1]}")
        pilot = stadi_sft.addestra(cartella, dati, *iniziale, "prova", versione)
        if not pilot["superato"]:
            raise RuntimeError(f"Pilot fallito per {stadio}: {pilot}")
        print(f"{stadio}: addestramento di due epoche")
        stadi_sft.addestra(cartella, dati, *iniziale, "finale", versione)
        iniziale, passo = checkpoint_scelto(cartella)
        pesi[stadio] = iniziale
        passi[stadio] = passo
        print(f"{stadio}: selezionato passo {passo}, SHA-256 {iniziale[1]}")
    return pesi, passi


def valuta(radice, pesi, passi, versione):
    """Confronta i tre modelli sugli stessi prompt e sui benchmark di ritenzione."""
    import torch

    risultati = {"ifeval": ifeval.esegui(radice, BENCHMARK, versione, pesi=pesi)}
    for stadio in STADI:
        cartella = radice / stadio
        modelli = {"base": pesi["base"], "sft": pesi[stadio]}
        altro = "smol-v3" if stadio == "formati-v4" else "formati-v4"
        modelli[altro] = pesi[altro]
        risultati[stadio] = stadi_sft.valuta_locale(
            cartella, RADICE / "data" / stadio, modelli
        )
        analizza_ifeval_sft.confronta(radice / "valutazioni/ifeval-01", cartella, modello=stadio)
        analizza_ifeval_sft.curve(cartella / "esecuzioni/finale/metriche.csv", cartella)
    # Il valutatore ufficiale usa la GPU da un processo separato.
    torch.cuda.empty_cache()
    risultati["ritenzione"] = ritenzione.valuta(radice, CORSO, pesi, passi)
    return risultati


def main():
    """Controlla il protocollo oppure avvia e riprende la pipeline completa."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verifica", action="store_true", help="Controlli offline senza GPU")
    args = parser.parse_args()
    verifica_protocollo()
    versione = versione_codice()
    print("Revisione:", versione["commit"])
    if args.verifica:
        return
    inizio = perf_counter()
    USCITA.mkdir(parents=True, exist_ok=True)
    scheda = USCITA / "versione.json"
    if scheda.exists() and leggi_json(scheda) != versione:
        raise RuntimeError("Ripresa incompatibile. Usare i sorgenti della run originale.")
    addestramento_sft.scrivi_json(scheda, versione)
    prepara_macchina()
    base = (USCITA / "condivisi" / riferimenti_base.BASE, SHA_BASE)
    pesi, passi = addestra_stadi(USCITA, base, versione)
    risultati = valuta(USCITA, pesi, passi, versione)
    risultati["secondi_ultima_esecuzione"] = perf_counter() - inizio
    risultati["checkpoint"] = {
        nome: str(file.relative_to(USCITA)) for nome, (file, _) in pesi.items()
    }
    addestramento_sft.scrivi_json(USCITA / "riepilogo.json", risultati)
    print(json.dumps(risultati["ifeval"], indent=2))
    print("Completato. Risultati in", USCITA)


if __name__ == "__main__":
    main()
