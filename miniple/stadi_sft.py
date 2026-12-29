"""Addestramento, selezione del checkpoint e test locali di Smol v3 e Formats v4."""

from collections import Counter
import math
from time import perf_counter

from data.scripts import prepara_smol_aperto, preparazione_dati

from miniple import addestramento_sft, preparazione_sft, riferimenti_base, valutazione_ifeval
from miniple.codifica_dati import token_padding

LIMITE_DEV = 384


def generazioni(cartella, righe, tokenizer, pesi):
    """Genera le risposte con decodifica greedy e verifica vincoli, lunghezza e copie."""
    cartella.mkdir(parents=True, exist_ok=True)
    prompt = [(r["id"], r["instruction"]) for r in righe]
    if len({r["id"] for r in righe}) != len(righe):
        raise ValueError(f"ID duplicati in {cartella}.")
    report = {}
    for nome, (pesi_file, sha) in pesi.items():
        destinazione = cartella / f"{nome}.jsonl"
        salvate = valutazione_ifeval.risposte_salvate(destinazione, prompt)
        if any(r["sha256_checkpoint"] != sha for r in salvate):
            raise ValueError(f"Checkpoint incompatibile con {destinazione}.")
        if len(salvate) < len(righe):
            generatore = valutazione_ifeval.carica_generatore(
                pesi_file, weights_only=nome != "base"
            )
            for riga in righe[len(salvate) :]:
                risposta, arresto = valutazione_ifeval.genera_risposta(
                    generatore,
                    tokenizer,
                    riga["instruction"],
                    limite_nuovi_token=LIMITE_DEV,
                )
                vincoli = [
                    prepara_smol_aperto.verifica(regola, risposta) for regola in riga["regole"]
                ]
                copia = prepara_smol_aperto.copia(riga["instruction"], risposta)
                salvate.append(
                    {
                        "key": riga["id"],
                        "prompt": riga["instruction"],
                        "response": risposta,
                        "attesa": riga["response"],
                        "rubrica": riga["regole"],
                        "famiglia": riga.get("famiglia_v4", "smol"),
                        "vincoli": vincoli,
                        "copia": copia,
                        "passa": all(vincoli) and not copia and len(risposta.split()) >= 16,
                        "motivo_arresto": arresto,
                        "sha256_checkpoint": sha,
                    }
                )
                if len(salvate) % 25 == 0 or len(salvate) == len(righe):
                    valutazione_ifeval.scrivi_jsonl(destinazione, salvate)
                    print(f"{cartella} {nome}: {len(salvate)}/{len(righe)}", flush=True)
            del generatore
        if [r["key"] for r in salvate] != [r["id"] for r in righe]:
            raise ValueError(f"Copertura incompleta in {destinazione}.")
        report[nome] = {
            "passano": sum(r["passa"] for r in salvate),
            "tutti_vincoli": sum(all(r["vincoli"]) for r in salvate),
            "totale": len(salvate),
            "copie": sum(r["copia"] for r in salvate),
            "arresti": Counter(r["motivo_arresto"] for r in salvate),
            "passano_per_famiglia": Counter(r["famiglia"] for r in salvate if r["passa"]),
            "totale_per_famiglia": Counter(r["famiglia"] for r in salvate),
        }
    addestramento_sft.scrivi_json(cartella / "riepilogo.json", report)
    return report


def aggiungi_ce(report, pesi, esempi, tokenizer, device):
    """Calcola la cross-entropy sullo split caricando un solo modello alla volta."""
    pad = token_padding(tokenizer)
    for nome, (file, _) in pesi.items():
        modello = preparazione_sft.carica_per_ce(file, device, base=nome == "base")
        report[nome]["ce"] = addestramento_sft.loss_dev(modello, esempi, pad, device)
        del modello


def configurazione(
    fase, train, dev, sha_train, sha_dev, sha_iniziale, sorgenti, torch_version, gpu
):
    """Costruisce il protocollo del pilot o della run completa in base ai pesi iniziali."""
    smol = sha_iniziale == riferimenti_base.SHA_BASE
    cfg = {
        "fase": fase,
        "braccio": "smol-aperto" if smol else "formati-v4",
        "seed": addestramento_sft.SEED,
        "epoche": 2,
        "learning_rate": 6e-5 if smol else 3e-5,
        "warmup": addestramento_sft.WARMUP,
        "microbatch": addestramento_sft.MICROBATCH,
        "batch_effettivo": addestramento_sft.BATCH,
        "intervallo_ripresa": 125,
        "salva_epoche": True,
        "precisione": "BF16",
        "sha256_train": sha_train,
        "sha256_dev": sha_dev,
        "sha256_base": riferimenti_base.SHA_BASE,
        "sha256_sorgenti": sorgenti,
        "torch": torch_version,
        "gpu": gpu,
    }
    if not smol:
        cfg["sha256_iniziale"] = sha_iniziale
    if fase == "prova":
        casi = train[:16]
        cfg.update(
            epoche=1,
            learning_rate=3e-4 if smol else 1.5e-4,
            intervallo_ripresa=24,
            campione_pilot=[r["id"] for r in casi],
            esempi_train=len(casi) * (48 if smol else 32),
            esempi_dev=len(casi),
        )
    else:
        cfg.update(esempi_train=len(train), esempi_dev=len(dev))
    return cfg


def scegli_epoca(report):
    """Privilegia la conformità e poi la CE minore, con precedenza alla prima epoca."""
    prima, seconda = report["epoca-1"], report["epoca-2"]
    if (seconda["passano"], -seconda["ce"]) > (prima["passano"], -prima["ce"]):
        return "epoca-2"
    return "epoca-1"


def addestra(radice, ingresso, iniziale, sha_iniziale, fase, versione):
    """Esegue un singolo stadio a partire dal Base o dal checkpoint Smol selezionato."""
    import torch

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Il dispositivo non supporta BF16.")
    torch.cuda.reset_peak_memory_stats(device)
    train, tokenizer, sha_train = preparazione_sft.prepara_split(radice, ingresso, "train")
    dev, _, sha_dev = preparazione_sft.prepara_split(radice, ingresso, "dev")
    if riferimenti_base.sha_file(iniziale) != sha_iniziale:
        raise ValueError("Il checkpoint di inizializzazione non coincide.")
    smol = sha_iniziale == riferimenti_base.SHA_BASE
    cartella = radice / "esecuzioni" / fase
    cfg = configurazione(
        fase,
        train,
        dev,
        sha_train,
        sha_dev,
        sha_iniziale,
        versione["sha256_sorgenti"],
        str(torch.__version__),
        torch.cuda.get_device_name(device),
    )
    if fase == "prova":
        casi = train[:16]
        dev_codificato = preparazione_sft.codifica(casi, tokenizer)
        train_codificato = dev_codificato * (cfg["esempi_train"] // len(casi))
        modello = preparazione_sft.carica_per_ce(iniziale, device, base=smol)
        pad, ce_esplicita = preparazione_sft.verifica_batch(
            modello, dev_codificato[:3], tokenizer, device
        )
        prima = addestramento_sft.loss_dev(modello, dev_codificato, pad, device)
        del modello
    else:
        if not preparazione_sft.leggi_json(radice / "esecuzioni/prova/sanity.json")["superato"]:
            raise ValueError("Il pilot non ha superato la soglia fissata.")
        train_codificato = preparazione_sft.codifica(train, tokenizer)
        dev_codificato = preparazione_sft.codifica(dev, tokenizer)
    addestramento_sft.esegui_braccio(
        cartella,
        {**versione, "configurazione": cfg},
        train_codificato,
        dev_codificato,
        tokenizer,
        iniziale,
        device,
    )
    run = preparazione_sft.leggi_json(cartella / "run.json")
    finale = cartella / "finale.pt"
    if fase == "prova":
        modello = preparazione_sft.carica_per_ce(finale, device, base=False)
        dopo = addestramento_sft.loss_dev(modello, dev_codificato, pad, device)
        esito = {
            "ce_iniziale": prima,
            "ce_pilot_ricaricato": dopo,
            "ce_esplicita": ce_esplicita,
            "superato": dopo < 0.65 * prima,
        }
        addestramento_sft.scrivi_json(cartella / "sanity.json", esito)
        return esito

    passi_epoca = math.ceil(len(train) / addestramento_sft.BATCH)
    intermedio = cartella / f"passo-{passi_epoca:04d}.pt"
    pesi = {
        ("base" if smol else "smol-v3"): (iniziale, sha_iniziale),
        "epoca-1": (intermedio, riferimenti_base.sha_file(intermedio)),
        "epoca-2": (finale, run["sha256_finale"]),
    }
    output = radice / "valutazioni/dev"
    inizio = perf_counter()
    report = generazioni(output, dev, tokenizer, pesi)
    aggiungi_ce(report, pesi, dev_codificato, tokenizer, device)
    scelto = scegli_epoca(report)
    if not smol and report[scelto]["passano"] <= report["smol-v3"]["passano"]:
        risultato = {
            "scelto": None,
            "risultati": report,
            "sha256_dev": sha_dev,
            "motivo": "Il dev non supera il checkpoint iniziale.",
        }
        addestramento_sft.scrivi_json(output / "selezione.json", risultato)
        return risultato
    file, sha = pesi[scelto]
    risultato = {
        "scelto": scelto,
        "checkpoint": str(file.relative_to(radice)),
        "sha256": sha,
        "passo": passi_epoca if scelto == "epoca-1" else run["passo"],
        "risultati": report,
        "sha256_dev": sha_dev,
        "secondi_selezione": perf_counter() - inizio,
    }
    addestramento_sft.scrivi_json(output / "selezione.json", risultato)
    return risultato


def valuta_locale(radice, ingresso, pesi):
    """Misura la conformità sul test indipendente e la CE su tutto lo split."""
    import torch

    righe, tokenizer, sha_test = preparazione_sft.prepara_split(radice, ingresso, "test")
    cartella = radice / "valutazioni/test"
    report = generazioni(cartella, righe, tokenizer, pesi)
    esempi = preparazione_sft.codifica(righe, tokenizer)
    aggiungi_ce(report, pesi, esempi, tokenizer, torch.device("cuda"))
    righe_metriche = {}
    for nome in pesi:
        righe_metriche[nome] = [
            {"key": r["key"], "strict": [r["passa"]]}
            for r in preparazione_dati.righe_jsonl(cartella / f"{nome}.jsonl")
        ]
    esito = {
        "sha256_test": sha_test,
        "risultati": report,
        "delta": valutazione_ifeval.differenza_appaiata(
            righe_metriche["sft"], righe_metriche["base"]
        ),
    }
    if "smol-v3" in pesi:
        esito["delta_v3"] = valutazione_ifeval.differenza_appaiata(
            righe_metriche["sft"], righe_metriche["smol-v3"]
        )
    if "formati-v4" in pesi:
        # Nel test Smol, sft indica v3. Misuriamo anche il modello finale v4.
        for nome, chiave in (("base", "delta_v4_base"), ("sft", "delta_v4_v3")):
            esito[chiave] = valutazione_ifeval.differenza_appaiata(
                righe_metriche["formati-v4"], righe_metriche[nome]
            )
    addestramento_sft.scrivi_json(cartella / "confronto.json", esito)
    return esito
