"""Prepara dati e pesi per la valutazione del fine-tuning."""

import json
import shutil

from data.scripts import preparazione_dati

from miniple import addestramento_sft, codifica_dati, riferimenti_base


def leggi_json(file):
    """Legge un file JSON."""
    return json.loads(file.read_text(encoding="utf-8"))


def codifica(righe, tokenizer):
    """Codifica il turno usando lo stesso prefisso della generazione."""
    return [
        codifica_dati.codifica_chat(
            r["instruction"],
            r["context"],
            r["response"],
            tokenizer,
            r["id"],
            r["token"],
        )
        for r in righe
    ]


def prepara_split(radice, origine, split):
    """Verifica le impronte della partizione e del tokenizer."""
    from tokenizers import Tokenizer

    cartella = radice / "dati"
    cartella.mkdir(exist_ok=True)
    file_rapporto = origine / "dati.json"
    rapporto = leggi_json(file_rapporto)
    file = origine / f"{split}.jsonl"
    impronta = rapporto["sha256"][file.name]
    destinazione = cartella / file.name
    for percorso, fonte, sha in (
        (destinazione, file, impronta),
        (cartella / file_rapporto.name, file_rapporto, riferimenti_base.sha_file(file_rapporto)),
    ):
        if not percorso.exists():
            tmp = percorso.with_suffix(".tmp")
            shutil.copyfile(fonte, tmp)
            if riferimenti_base.sha_file(tmp) != sha:
                raise ValueError(f"SHA-256 inatteso per {fonte}.")
            tmp.replace(percorso)
        elif riferimenti_base.sha_file(percorso) != sha:
            raise ValueError(f"Dati diversi già presenti in {percorso}.")
    file_tokenizer = radice / "condivisi/tokenizer.json"
    if riferimenti_base.sha_file(file_tokenizer) != rapporto["sha256_tokenizer"]:
        raise ValueError("Il tokenizer locale non coincide con la release.")
    righe = preparazione_dati.righe_jsonl(destinazione)
    if any(r["split"] != split for r in righe):
        raise ValueError(f"Split misto in {destinazione}.")
    return righe, Tokenizer.from_file(str(file_tokenizer)), impronta


def carica_per_ce(file, device, base):
    """Carica il modello in modalità di valutazione con attenzione SDPA."""
    from model import MiniPLE, MiniPLEConfig
    import torch

    stato = torch.load(file, map_location="cpu", weights_only=not base)
    cfg = MiniPLEConfig.from_checkpoint(stato["model_config"])
    cfg.attn_backend = "sdpa"
    cfg.loss_backend = "chunked"
    cfg.gradient_checkpointing = False
    cfg.ce_chunk_size = 512
    modello = MiniPLE(cfg)
    modello.load_state_dict(stato["model"], strict=True)
    return modello.to(device).eval()


def verifica_batch(modello, esempi, tokenizer, device):
    """Confronta loss mascherata, proiezione esplicita, shift e padding."""
    import torch
    from torch.nn import functional as F

    pad = codifica_dati.token_padding(tokenizer)
    ids, labels = addestramento_sft.colleziona(esempi, pad, device)
    for i, e in enumerate(esempi):
        n = len(e.input_ids)
        inizio = n - len(e.risposta_ids)
        assert ids[i, inizio].item() == tokenizer.token_to_id("<|assistant_start|>")
        assert labels[i, n - 1].item() == tokenizer.token_to_id("<|assistant_end|>")
        assert (labels[i, :inizio] == codifica_dati.IGNORA).all()
        assert (labels[i, n:] == codifica_dati.IGNORA).all()
        assert torch.equal(labels[i, inizio : n - 1], ids[i, inizio + 1 : n])
    maschera = labels != codifica_dati.IGNORA
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16):
        hidden = modello._decoder(ids)
        logits = F.linear(hidden[maschera], modello.token_embedding.weight)
        esplicita = F.cross_entropy(logits.float(), labels[maschera], reduction="sum")
        trainer = addestramento_sft.somma_loss(modello, esempi, pad, device)
    torch.testing.assert_close(trainer, esplicita, rtol=2e-5, atol=1e-3)
    return pad, float(esplicita / maschera.sum())
