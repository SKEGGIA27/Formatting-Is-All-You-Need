"""Definisce il formato del turno e le costanti di tokenizzazione condivise."""

SEED = 1337
LIMITE_TOKEN = 1024
SHA_TOKENIZER = "78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272"


def testo_chat(istruzione, contesto, risposta):
    """Separa il contesto con un a capo solo quando è presente."""
    prompt = istruzione
    if contesto:
        prompt += "\n" + contesto
    return (
        f"<|bos|><|user_start|>{prompt}<|user_end|>"
        f"<|assistant_start|>{risposta}<|assistant_end|>"
    )
