"""Genera una risposta con decodifica greedy usando un checkpoint SFT verificato."""

import argparse
from pathlib import Path
import sys

from miniple import riferimenti_base, valutazione_ifeval
from miniple.riferimenti_base import RADICE, sha_file


def verifica_pesi(file):
    """Identifica il checkpoint del team dall'impronta, anche se rinominato."""
    impronta = sha_file(file)
    for riga in (RADICE / "models/SHA256SUMS").read_text().splitlines():
        attesa, nome = riga.split()
        if attesa == impronta and nome != "miniple-50b.pt":
            return nome
    raise ValueError("Il file non corrisponde a un checkpoint SFT della release.")


def main():
    """Carica il modello senza ottimizzatore ed emette solo la risposta su stdout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", help="Istruzione in testo semplice")
    parser.add_argument("--checkpoint", type=Path, default=RADICE / "models/formati-v4-epoca-2.pt")
    parser.add_argument("--sorgente", type=Path, default=RADICE / "analisi/miniple-challenge")
    parser.add_argument("--limite", type=int, default=valutazione_ifeval.LIMITE_GENERAZIONE)
    args = parser.parse_args()
    if not 1 <= args.limite <= valutazione_ifeval.LIMITE_GENERAZIONE:
        parser.error("Il limite deve essere compreso fra 1 e 1536 token.")
    from tokenizers import Tokenizer
    import torch

    if not torch.cuda.is_available():
        parser.error("La generazione richiede una GPU CUDA con FlashAttention.")
    sorgente = args.sorgente.resolve()
    riferimenti_base.verifica_sorgente(sorgente)
    file_tokenizer = sorgente / riferimenti_base.TOKENIZER
    if sha_file(file_tokenizer) != riferimenti_base.SHA_TOKENIZER:
        raise ValueError("Tokenizer diverso da quello della run.")
    print(verifica_pesi(args.checkpoint), file=sys.stderr)
    sys.path.insert(0, str(sorgente))
    tokenizer = Tokenizer.from_file(str(file_tokenizer))
    generatore = valutazione_ifeval.carica_generatore(args.checkpoint)
    testo, arresto = valutazione_ifeval.genera_risposta(
        generatore, tokenizer, args.prompt, limite_nuovi_token=args.limite
    )
    print(testo)
    print("Arresto:", arresto, file=sys.stderr)


if __name__ == "__main__":
    main()
