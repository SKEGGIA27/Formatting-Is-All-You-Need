"""Prepara Formats v4 con esempi originali e adattati a sette famiglie di vincoli."""

import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
import re

from data.scripts import audit_ifeval, prepara_smol_aperto, prepara_split, preparazione_dati

from miniple import addestramento_sft, riferimenti_base, valutazione_ifeval

FAMIGLIE = (
    "senza_virgole",
    "citazione",
    "maiuscolo",
    "oggetto_json",
    "placeholder",
    "parole",
    "frequenza",
)
CAMPI_JSON = ("answer", "explanation", "reply", "summary", "content", "details")
SEGNALIBRI = ("location", "time", "recipient", "material", "quantity", "name", "date")
SEED = 1399


def variante(riga, famiglia, rng):
    """Combina un compito indipendente con un vincolo verificabile."""
    compito = riga["compito"]
    risposta = riga["response"]
    regola = {"tipo": famiglia}
    if not 28 <= len(risposta.split()) <= 200 or prepara_smol_aperto.copia(compito, risposta):
        return None
    if "<|" in compito or "<|" in risposta:
        return None
    if famiglia == "senza_virgole":
        vincolo = rng.choice(
            (
                "Leave out commas throughout your answer.",
                "Do not type a comma anywhere in the output.",
                "Use punctuation as needed, but omit every comma.",
            )
        )
        risposta = risposta.replace(", ", "; ").replace(",", "")
    elif famiglia == "citazione":
        vincolo = rng.choice(
            (
                "Put quotation marks around the entire reply.",
                "Enclose your answer in one pair of double quotes.",
                "Start and finish the full reply with a double quotation mark.",
            )
        )
        risposta = '"' + risposta.replace('"', "'") + '"'
    elif famiglia == "maiuscolo":
        vincolo = rng.choice(
            (
                "Write your whole answer in uppercase letters.",
                "Use capital letters everywhere in the response.",
                "Make the entire reply all caps.",
            )
        )
        risposta = risposta.upper()
    elif famiglia == "oggetto_json":
        chiave = rng.choice(CAMPI_JSON)
        regola["chiave"] = chiave
        vincolo = rng.choice(
            (
                f'Send a valid JSON object with the text in the "{chiave}" field.',
                f'Serialize the response as JSON using the single key "{chiave}".',
                f'Give only an object in JSON and place your reply under "{chiave}".',
            )
        )
        risposta = json.dumps({chiave: risposta}, ensure_ascii=False)
    elif famiglia == "placeholder":
        risposta = risposta.replace("[", "(").replace("]", ")")
        n = rng.randint(2, 4)
        regola.update(n=n, relazione="exactly")
        vincolo = (
            f"After the reply leave exactly {n} editable fields for a reader. "
            "Put each field name in square brackets."
        )
        risposta += "\n\n" + " ".join(f"[{x}]" for x in rng.sample(SEGNALIBRI, k=n))
    elif famiglia == "parole":
        n = len(prepara_smol_aperto.PAROLA.findall(risposta))
        relazione = rng.choice(("at least", "less than"))
        soglia = n - rng.randint(2, 12) if relazione == "at least" else n + rng.randint(1, 10)
        regola.update(n=soglia, relazione=relazione)
        vincolo = rng.choice(
            (
                f"Keep the length to {relazione} {soglia} words.",
                f"Your whole reply should run {relazione} {soglia} words.",
            )
        )
    else:
        parole = sorted(set(re.findall(r"\b[a-z]{4,10}\b", risposta.lower())))
        if not parole:
            return None
        valore = rng.choice(parole)
        n = len(re.findall(rf"\b{valore}\b", risposta, re.IGNORECASE))
        regola.update(n=n, relazione="exactly", unita="word", valore=valore)
        unita = "time" if n == 1 else "times"
        vincolo = f'The word "{valore}" must occur exactly {n} {unita} in your answer.'
    parti = (compito, vincolo) if rng.random() < 0.6 else (vincolo, compito)
    istruzione = "\n\n".join(parti)
    regole = [regola]
    # Alterna vincoli singoli e due vincoli compatibili con lo stesso contenuto.
    if famiglia in ("parole", "frequenza") and rng.random() < 0.25:
        istruzione += "\nAvoid commas."
        risposta = risposta.replace(", ", "; ").replace(",", "")
        regole.append({"tipo": "senza_virgole"})
    if not all(prepara_smol_aperto.verifica(r, risposta) for r in regole):
        return None
    return {
        **riga,
        "id": f"v4-{famiglia}-{riga['id']}",
        "instruction": istruzione,
        "response": risposta,
        "regole": regole,
        "famiglia_v4": famiglia,
    }


def prepara(args):
    """Adatta ogni partizione, esclude le sovrapposizioni e ricodifica le risposte."""
    from tokenizers import Tokenizer

    riferimento = preparazione_dati.righe_jsonl(args.ifeval)
    if riferimenti_base.sha_file(args.ifeval) != valutazione_ifeval.SHA_PROMPT:
        raise ValueError("La revisione del riferimento IFEval è diversa.")
    if riferimenti_base.sha_file(args.tokenizer) != prepara_split.SHA_TOKENIZER:
        raise ValueError("Il tokenizer non coincide con la release.")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    fonte = json.loads((args.origine / "dati.json").read_text())
    rng = Random(SEED)
    args.output.mkdir(parents=True, exist_ok=True)
    rapporto = {
        "seed": SEED,
        "sha256_sorgente": fonte["sha256"],
        "sha256_ifeval": valutazione_ifeval.SHA_PROMPT,
        "sha256_tokenizer": prepara_split.SHA_TOKENIZER,
        "sha256": {},
        "split": {},
    }
    for split in ("train", "dev", "test"):
        ingresso = args.origine / f"{split}.jsonl"
        if riferimenti_base.sha_file(ingresso) != fonte["sha256"][ingresso.name]:
            raise ValueError(f"Il manifest v3 di {split} non coincide.")
        disponibili = preparazione_dati.righe_jsonl(ingresso)
        rng.shuffle(disponibili)
        quota = 300 if split == "train" else 28
        righe = []
        conti = Counter()
        for i, record in enumerate(disponibili):
            if i < quota * len(FAMIGLIE):
                righe.append({**record, "famiglia_v4": "replay"})
                continue
            ordine = list(FAMIGLIE)
            rng.shuffle(ordine)
            for famiglia in ordine:
                # Genera esempi in più per compensare gli scarti del controllo IFEval.
                if conti[famiglia] >= quota + 20:
                    continue
                esempio = variante(record, famiglia, rng)
                if esempio is not None:
                    righe.append(esempio)
                    conti[famiglia] += 1
                    break
        dati, scarti = audit_ifeval.audit_ifeval(righe, riferimento)
        conti.clear()
        puliti = []
        target = 0
        for riga in dati:
            famiglia = riga["famiglia_v4"]
            if famiglia != "replay" and conti[famiglia] >= quota:
                continue
            chat = prepara_split.testo_chat(riga["instruction"], "", riga["response"])
            riga["token"] = len(tokenizer.encode(chat, add_special_tokens=False).ids)
            if riga["token"] > 768:
                continue
            conti[famiglia] += 1
            puliti.append(riga)
            target += len(
                tokenizer.encode(
                    riga["response"] + "<|assistant_end|>", add_special_tokens=False
                ).ids
            )
        rng.shuffle(puliti)
        file = args.output / ingresso.name
        valutazione_ifeval.scrivi_jsonl(file, puliti)
        rapporto["sha256"][file.name] = riferimenti_base.sha_file(file)
        rapporto["split"][split] = {
            "esempi": len(puliti),
            "famiglie": conti,
            "scarti_ifeval": scarti,
            "token_supervisionati": target,
        }
    addestramento_sft.scrivi_json(args.output / "dati.json", rapporto)
    print(json.dumps(rapporto, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for nome in ("origine", "tokenizer", "ifeval", "output"):
        parser.add_argument(f"--{nome}", type=Path, required=True)
    prepara(parser.parse_args())
