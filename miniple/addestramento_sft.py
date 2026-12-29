"""Trainer condiviso per il fine-tuning supervisionato di MiniPLE."""

import csv
from dataclasses import asdict
import json
import math
import random
from time import perf_counter

from data.scripts.prepara_split import SEED

from miniple import codifica_dati, riferimenti_base

MICROBATCH = 4
BATCH = 16
WARMUP = 0.05
COLONNE = (
    "passo", "fase", "loss", "learning_rate", "secondi", "token_input", "token_supervisionati"
)


def scrivi_json(file, dati):
    """Sostituisce un JSON solo dopo averlo scritto per intero."""
    temporaneo = file.with_suffix(".tmp")
    temporaneo.write_text(json.dumps(dati, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporaneo.replace(file)


def scrivi_metriche(file, righe):
    """Salva le metriche di training e validazione."""
    temporaneo = file.with_suffix(".tmp")
    with temporaneo.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(COLONNE)
        writer.writerows(righe)
    temporaneo.replace(file)


def salva_pesi(file, dati):
    """Salva il checkpoint con una sostituzione atomica."""
    import torch

    temporaneo = file.with_suffix(".tmp")
    torch.save(dati, temporaneo)
    temporaneo.replace(file)


def colleziona(esempi, pad, device):
    """Aggiunge padding a destra e lo esclude dai target."""
    import torch

    lunghezza = max(len(esempio.input_ids) for esempio in esempi)
    input_ids = torch.full((len(esempi), lunghezza), pad, dtype=torch.long)
    labels = torch.full_like(input_ids, codifica_dati.IGNORA)
    for i, esempio in enumerate(esempi):
        n = len(esempio.input_ids)
        input_ids[i, :n] = torch.tensor(esempio.input_ids)
        labels[i, :n] = torch.tensor(esempio.labels)
    return input_ids.to(device), labels.to(device)


def somma_loss(modello, esempi, pad, device):
    """Somma la cross-entropy a vocabolario pieno sui soli token supervisionati."""
    import torch

    input_ids, labels = colleziona(esempi, pad, device)
    maschera = labels != codifica_dati.IGNORA
    # La proiezione sul vocabolario serve solo per le posizioni con un target.
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        hidden = modello._decoder(input_ids)
        target = labels[maschera]
        return modello._linear_ce(hidden[maschera], target) * target.numel()


def passo_training(modello, ottimizzatore, batch, pad, device, microbatch):
    """Accumula gradienti normalizzando sui token dell'intero batch effettivo."""
    n_target = sum(len(esempio.risposta_ids) for esempio in batch)
    ottimizzatore.zero_grad(set_to_none=True)
    totale = 0
    for i in range(0, len(batch), microbatch):
        somma = somma_loss(modello, batch[i : i + microbatch], pad, device)
        (somma / n_target).backward()
        totale = totale + somma.detach()
    loss = totale.item() / n_target
    if not math.isfinite(loss):
        raise ValueError(f"Loss di training non finita: {loss}.")
    ottimizzatore.step()
    return loss, n_target


def loss_dev(modello, dev, pad, device, microbatch=MICROBATCH):
    """Restituisce la media pesata per token sul dev."""
    import torch

    modello.eval()
    with torch.inference_mode():
        totale = torch.zeros((), device=device)
        for i in range(0, len(dev), microbatch):
            totale += somma_loss(modello, dev[i : i + microbatch], pad, device)
    modello.train()
    loss = totale.item() / sum(len(esempio.risposta_ids) for esempio in dev)
    if not math.isfinite(loss):
        raise ValueError(f"Loss di validazione non finita: {loss}.")
    return loss


def fattore_lr(passo, passi, warmup):
    """Calcola il moltiplicatore del learning rate per warmup e decadimento coseno."""
    # Lascia almeno un aggiornamento al coseno anche per run molto corte.
    passi_warmup = min(passi - 1, math.ceil(warmup * passi))
    if passo < passi_warmup:
        return (passo + 1) / passi_warmup
    frazione = (passo - passi_warmup) / (passi - passi_warmup)
    return (1 + math.cos(math.pi * frazione)) / 2


def prova_ricaricamento(modello, file, esempio, tokenizer, device):
    """Ricarica il checkpoint del pilot e valuta una breve risposta greedy su dev."""
    import torch
    from torch.nn import functional as F

    stato = torch.load(file, map_location="cpu", weights_only=True)
    modello.load_state_dict(stato["model"], strict=True)
    modello.eval()
    lunghezza_prompt = len(esempio.input_ids) - len(esempio.risposta_ids) + 1
    ids = esempio.input_ids[:lunghezza_prompt]
    fine = tokenizer.token_to_id("<|assistant_end|>")
    prodotti = []
    with torch.inference_mode(), torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        for _ in range(min(32, modello.cfg.max_seq_len - len(ids))):
            input_ids = torch.tensor([ids], device=device)
            hidden = modello._decoder(input_ids)[:, -1]
            token = F.linear(hidden, modello.token_embedding.weight).argmax().item()
            if token == fine:
                break
            prodotti.append(token)
            ids.append(token)
    risposta = tokenizer.decode(prodotti, skip_special_tokens=False)
    attesa = tokenizer.decode(esempio.risposta_ids[:-1], skip_special_tokens=False)
    return {"risposta": risposta, "attesa": attesa, "esatta": risposta.strip() == attesa.strip()}


def esegui_braccio(cartella, impostazioni, train, dev, tokenizer, base, device):
    """Addestra il modello e riprende dallo stato salvato se la configurazione coincide."""
    from model import MiniPLE, MiniPLEConfig
    import torch

    inizio = perf_counter()
    cartella.mkdir(parents=True, exist_ok=True)
    scheda = cartella / "run.json"
    ripresa = cartella / "ripresa.pt"
    finale = cartella / "finale.pt"
    protocollo = impostazioni["configurazione"]
    epoche = protocollo["epoche"]
    microbatch = protocollo["microbatch"]
    intervallo_ripresa = protocollo["intervallo_ripresa"]
    run = {**impostazioni, "stato": "in_corso", "secondi_gpu": 0, "passo": 0}
    if scheda.exists():
        run = json.loads(scheda.read_text(encoding="utf-8"))
        if run["configurazione"] != protocollo:
            raise ValueError(
                f"{cartella.name} ha una configurazione diversa. Usa un altro tentativo."
            )
        if run["stato"] == "completato":
            if riferimenti_base.sha_file(finale) != run["sha256_finale"]:
                raise ValueError(f"Checkpoint finale non valido per {cartella.name}.")
            print(f"{cartella.name} già completato.", flush=True)
            return
        run.update(stato="in_corso", comando=impostazioni["comando"])
        run.pop("motivo", None)

    stato = None
    metriche = []
    passo = token_input = token_target = 0
    secondi_precedenti = run["secondi_gpu"]
    scrivi_json(scheda, run)
    try:
        random.seed(SEED)
        torch.manual_seed(SEED)
        if ripresa.exists():
            stato = torch.load(ripresa, map_location="cpu", weights_only=True)
            if stato["configurazione"] != protocollo:
                raise ValueError(f"Checkpoint di ripresa incompatibile per {cartella.name}.")
            pesi = stato
        else:
            # Il checkpoint Base contiene stati NumPy. Il suo hash è già stato verificato.
            pesi = torch.load(base, map_location="cpu", weights_only=False)
        cfg = MiniPLEConfig.from_checkpoint(pesi["model_config"])
        cfg.attn_backend = "sdpa"
        cfg.loss_backend = "chunked"
        cfg.gradient_checkpointing = True
        cfg.ce_chunk_size = 512
        modello = MiniPLE(cfg)
        modello.load_state_dict(pesi["model"], strict=True)
        del pesi
        modello.to(device).train()
        ottimizzatore = torch.optim.AdamW(modello.parameters(), lr=protocollo["learning_rate"])
        passi_epoca = math.ceil(len(train) / BATCH)
        passi = epoche * passi_epoca
        warmup = protocollo["warmup"]
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            ottimizzatore, lr_lambda=lambda t: fattore_lr(t, passi, warmup)
        )
        if stato is not None:
            ottimizzatore.load_state_dict(stato["optimizer"])
            scheduler.load_state_dict(stato["scheduler"])
            torch.set_rng_state(stato["torch_rng"])
            if device.type == "cuda":
                torch.cuda.set_rng_state(stato["cuda_rng"])
            random.setstate(stato["python_rng"])
            passo = stato["passo"]
            token_input, token_target = stato["token_input"], stato["token_supervisionati"]
            metriche = stato["metriche"]
            secondi_precedenti = max(secondi_precedenti, stato["secondi_gpu"])
            del stato

        pad = codifica_dati.token_padding(tokenizer)
        quarti = {math.ceil(passi_epoca * frazione / 4) for frazione in range(1, 5)}
        for indice in range(passo, passi):
            epoca, indice_nell_epoca = divmod(indice, passi_epoca)
            posizione = indice_nell_epoca * BATCH
            batch = train[posizione : posizione + BATCH]
            lr = ottimizzatore.param_groups[0]["lr"]
            loss, n_target = passo_training(modello, ottimizzatore, batch, pad, device, microbatch)
            scheduler.step()
            passo = indice + 1
            token_input += sum(len(esempio.input_ids) for esempio in batch)
            token_target += n_target
            secondi = secondi_precedenti + perf_counter() - inizio
            metriche.append((passo, "train", loss, lr, secondi, token_input, token_target))
            valida = indice_nell_epoca + 1 in quarti
            if valida:
                validazione = loss_dev(modello, dev, pad, device, microbatch)
                secondi = secondi_precedenti + perf_counter() - inizio
                metriche.append(
                    (passo, "dev", validazione, lr, secondi, token_input, token_target)
                )
                print(
                    f"{cartella.name} epoca {epoca + 1}/{epoche}, passo {passo}/{passi}: "
                    f"train {loss:.4f}, dev {validazione:.4f}",
                    flush=True,
                )
            if valida or passo % intervallo_ripresa == 0:
                run.update(passo=passo, secondi_gpu=secondi, ore_gpu=secondi / 3600)
                if protocollo["salva_epoche"] and passo < passi and passo % passi_epoca == 0:
                    salva_pesi(cartella / f"passo-{passo:04d}.pt", {
                        "model": modello.state_dict(), "model_config": asdict(cfg),
                    })
                salva_pesi(ripresa, {
                    "model": modello.state_dict(), "model_config": asdict(cfg),
                    "optimizer": ottimizzatore.state_dict(), "scheduler": scheduler.state_dict(),
                    "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
                    "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None,
                    "configurazione": protocollo, "passo": passo,
                    "epoca": epoca + 1, "posizione": posizione + len(batch),
                    "metriche": metriche, "secondi_gpu": secondi,
                    "token_input": token_input, "token_supervisionati": token_target,
                })
                scrivi_metriche(cartella / "metriche.csv", metriche)
                scrivi_json(scheda, run)

        salva_pesi(finale, {"model": modello.state_dict(), "model_config": asdict(cfg)})
        if protocollo["fase"] == "prova":
            run["prova_ricaricamento"] = prova_ricaricamento(
                modello, finale, dev[0], tokenizer, device
            )
        if device.type == "cuda":
            run["picco_memoria_byte"] = torch.cuda.max_memory_allocated()
        secondi = secondi_precedenti + perf_counter() - inizio
        run.update(
            stato="completato", passo=passo, secondi_gpu=secondi, ore_gpu=secondi / 3600,
            token_input=token_input, token_supervisionati=token_target,
            token_input_al_secondo=token_input / secondi, loss_dev_finale=metriche[-1][2],
            checkpoint_finale=str(finale), sha256_finale=riferimenti_base.sha_file(finale),
        )
        scrivi_metriche(cartella / "metriche.csv", metriche)
        scrivi_json(scheda, run)
        ripresa.unlink(missing_ok=True)
    except (Exception, KeyboardInterrupt) as errore:
        if run["stato"] != "completato":
            secondi = secondi_precedenti + perf_counter() - inizio
            run.update(
                stato="interrotto", motivo=str(errore), secondi_gpu=secondi, ore_gpu=secondi / 3600
            )
            scrivi_json(scheda, run)
        raise
