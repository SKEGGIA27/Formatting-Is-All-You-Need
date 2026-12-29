"""Codifica delle conversazioni e dei target per il fine-tuning."""

from dataclasses import dataclass

from data.scripts.prepara_split import LIMITE_TOKEN, testo_chat

IGNORA = -100


@dataclass
class Esempio:
    input_ids: list[int]
    labels: list[int]
    risposta_ids: list[int]


def token_padding(tokenizer):
    """Usa BOS solo se il tokenizer non definisce un token di padding."""
    pad = tokenizer.token_to_id("<|pad|>")
    return tokenizer.token_to_id("<|bos|>") if pad is None else pad


def codifica_chat(istruzione, contesto, output, tokenizer, riga, numero_token):
    """Codifica un turno e verifica conteggio, confini e shift dei target."""
    suffisso = f"{output}<|assistant_end|>"
    chat = testo_chat(istruzione, contesto, output)
    ids = tokenizer.encode(chat, add_special_tokens=False).ids
    risposta = tokenizer.encode(suffisso, add_special_tokens=False).ids
    inizio = len(ids) - len(risposta)
    if (
        inizio < 1
        or ids[inizio:] != risposta
        or ids[inizio - 1] != tokenizer.token_to_id("<|assistant_start|>")
        or ids[-1] != tokenizer.token_to_id("<|assistant_end|>")
    ):
        raise ValueError(f"Confine della risposta inatteso alla riga {riga}.")
    if len(ids) > LIMITE_TOKEN or len(ids) != numero_token:
        raise ValueError(f"Conteggio token inatteso alla riga {riga}.")

    # La posizione che contiene assistant_start predice il primo token della risposta.
    labels = [IGNORA] * (inizio - 1) + risposta
    return Esempio(ids[:-1], labels, risposta)
