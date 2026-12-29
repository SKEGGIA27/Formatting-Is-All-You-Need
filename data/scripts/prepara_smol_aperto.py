"""Verifica risposte aperte Smol-Constraints e riformula i vincoli sostenuti dai riferimenti."""

import argparse
from collections import Counter
from itertools import pairwise
import json
from operator import eq, ge, gt, le, lt
from pathlib import Path
from random import Random
import re

from data.scripts import audit_ifeval, prepara_split, preparazione_dati

from miniple import addestramento_sft, riferimenti_base, valutazione_ifeval

REVISIONE = "2c849df362d03e68c3a78d3208e43fd1144b7f07"
SHA_SMOL = "3369eaff911d3511ee21561a3b8607e1acfd773a6ade80f4759490ffdcce7ba4"
OPERATORI = {"exactly": eq, "at least": ge, "at most": le, "less than": lt, "more than": gt}
QUANTITA = r"(?:(exactly|at least|at most|less than|more than) )?(\d+)"
INTRO = r"(?:your|the) (?:entire )?(?:response|answer|reply) (?:must|should) "
VERBO = r"(?:contain|include|have|be) "
PUNTO = r"[.!]?"
TESTO = r"(?:\[([^\]\n]+)\]|\"([^\"\n]+)\"|'([^'\n]+)')"
PATTERN = {
    "parole": rf"(?:{INTRO}{VERBO}|(?:answer|respond) with ){QUANTITA} words\b{PUNTO}",
    "frasi": rf"(?:{INTRO}{VERBO}|(?:and )?){QUANTITA} sentences\b{PUNTO}",
    "lista": rf"{INTRO}{VERBO}{QUANTITA} bullet points?\b{PUNTO}",
    "placeholder": rf"{INTRO}{VERBO}{QUANTITA} placeholders? represented by square brackets(?:, such as \[[^\]\n]+\])?{PUNTO}",
    "paragrafi": rf"(?:there (?:must|should) be |{INTRO}{VERBO}){QUANTITA} paragraphs?\b{PUNTO}",
    "evidenzia": rf"highlight {QUANTITA} sections? (?:in (?:your|the) (?:response|answer) )?with markdown{PUNTO}",
    "sezioni": rf"{INTRO}{VERBO}{QUANTITA} sections\b[.!]\s*mark the beginning of each section with ([A-Za-z]+) X, such as: [A-Za-z]+ 1{PUNTO}",
    "frequenza": rf"(?:in your (?:response|answer),\s*)?the (word|letter) [\[\"']?([\w-]+)[\]\"']? should appear {QUANTITA} times\b{PUNTO}",
    "titolo": rf"{INTRO}(?:also )?contain a title, wrapped in double angular brackets(?:, such as <<[^<>\n]+>>)?{PUNTO}",
    "minuscolo": r"(?:your (?:entire )?response should be in English, and )?in all lowercase letters\.?(?:\s*no capital letters are allowed\.)?",
    "maiuscolo": r"(?:your (?:entire )?response should be in English, and )?in all uppercase letters\.?(?:\s*no lowercase letters are allowed\.)?",
    "postilla": r"(?:at the end of your (?:answer|response),\s*)?(?:please )?(?:explicitly )?add a postscript starting with (\[?P\.(?:P\.)?S\.\]?|Postscript:)\.?",
    "fine": rf"(?:finish|end) (?:your )?(?:response|answer) with (?:this|the) exact phrase {TESTO}{PUNTO}(?:\s*no other words should follow this phrase{PUNTO})?",
    "parole_obbligatorie": r"(?<!not )\binclude (?:the )?keywords?\s*:?\s*(\[[^\]\n]+\]|[^\n.!?]+?)(?: in (?:your|the) (?:answer|response))?(?:[.!]|$)",
    "parole_vietate": rf"(?:do not|don't) (?:include|use) the (?:word|keyword) {TESTO}(?: in (?:your|the) (?:answer|response))?{PUNTO}",
}
PATTERN = {tipo: re.compile(exp, re.IGNORECASE) for tipo, exp in PATTERN.items()}
RUMORE = re.compile(
    r"use the markdown bullet points such as:\s*\*\s*this is point 1[.!]?|"
    r"paragraphs are separated with the markdown divider:\s*\*\*\*|"
    r"\b(?:also|additionally),?\s+(?=[.!?]|$)",
    re.IGNORECASE,
)
NON_TRATTATO = re.compile(
    r"\b(?:at least|at most|exactly|no more than|fewer than|more than|less than|"
    r"make sure|wrapped|placeholders?|postscript|highlight|end your|start your|"
    r"must contain|should contain|do not include|keywords?|no capital letters)\b",
    re.IGNORECASE,
)
FRASE = re.compile(r"[.!?]+(?=\s|$)")
PAROLA = re.compile(r"\b\w+(?:['’-]\w+)*\b")
RIGHE_FORMATO = ("lista", "placeholder", "paragrafi", "evidenzia", "sezioni")


def estrai(prompt):
    """Estrae i vincoli riconosciuti e mantiene il compito senza i template originali."""
    prompt = RUMORE.sub(" ", prompt)
    vincoli = sorted(
        (m.start(), m.end(), tipo, m.groups())
        for tipo, pattern in PATTERN.items()
        for m in pattern.finditer(prompt)
    )
    if not vincoli or any(a[1] > b[0] for a, b in pairwise(vincoli)):
        return "", []
    regole = []
    testo = prompt
    for inizio, fine, tipo, args in reversed(vincoli):
        testo = testo[:inizio] + " " + testo[fine:]
        regola = {"tipo": tipo}
        if tipo in ("parole", "frasi", *RIGHE_FORMATO):
            regola.update(relazione=(args[0] or "exactly").lower(), n=int(args[1]))
            if tipo == "sezioni":
                regola["marcatore"] = args[2]
        elif tipo == "frequenza":
            regola.update(
                unita=args[0].lower(),
                valore=args[1],
                n=int(args[3]),
                relazione=(args[2] or "exactly").lower(),
            )
        elif tipo in ("fine", "parole_vietate"):
            regola["valore"] = next(a for a in args if a is not None)
        elif tipo == "postilla":
            regola["valore"] = args[0].strip("[]")
        elif tipo == "parole_obbligatorie":
            parole = re.split(r"\s*(?:,\s*(?:and\s+)?|\band\b)\s*", args[0].strip("[]"))
            regola["valori"] = [p.strip(" '\"[]") for p in parole if p.strip(" '\"[]")]
            if not regola["valori"] or any(len(p.split()) > 4 for p in regola["valori"]):
                return "", []
        regole.append(regola)
    testo = re.sub(r"[ \t]+", " ", testo).strip(" .:-\n\t")
    if len(PAROLA.findall(testo)) < 6 or NON_TRATTATO.search(testo) or "<<" in testo:
        return "", []
    return testo, list(reversed(regole))


def presente(parola, risposta):
    """Verifica il termine intero, con confini Unicode."""
    return re.search(rf"(?<!\w){re.escape(parola)}(?!\w)", risposta, re.IGNORECASE)


def verifica(regola, risposta):
    """Controlla un vincolo con regole deterministiche."""
    testo = risposta.strip()
    if not testo:
        return False
    tipo = regola["tipo"]
    if tipo == "senza_virgole":
        return "," not in testo
    if tipo == "citazione":
        return len(testo) > 2 and testo[0] == testo[-1] == '"' and '"' not in testo[1:-1]
    if tipo == "oggetto_json":
        try:
            coppie = json.loads(testo, object_pairs_hook=list)
        except ValueError:
            return False
        return (
            isinstance(coppie, list)
            and len(coppie) == 1
            and (
                isinstance(coppie[0], tuple)
                and coppie[0][0] == regola["chiave"]
                and isinstance(coppie[0][1], str)
                and bool(coppie[0][1].strip())
            )
        )
    if tipo == "titolo":
        return bool(re.search(r"<<[^<>\n]+>>", testo))
    if tipo == "minuscolo":
        return testo.islower()
    if tipo == "maiuscolo":
        return testo.isupper()
    if tipo == "postilla":
        return bool(re.search(rf"(?im)^{re.escape(regola['valore'])}\s*\S", testo))
    if tipo == "fine":
        return testo.endswith(regola["valore"])
    if tipo == "parole_obbligatorie":
        return all(presente(p, testo) for p in regola["valori"])
    if tipo == "parole_vietate":
        return not presente(regola["valore"], testo)
    if tipo == "parole":
        n = len(PAROLA.findall(testo))
    elif tipo == "frasi":
        n = len(FRASE.findall(testo))
    elif tipo == "lista":
        n = len(re.findall(r"(?m)^[ \t]*[-*] \S", testo))
    elif tipo == "placeholder":
        n = len(re.findall(r"\[[^\[\]\n]+\]", testo))
    elif tipo == "paragrafi":
        n = len([p for p in re.split(r"(?m)^\s*\*\*\*\s*$", testo) if p.strip()])
    elif tipo == "evidenzia":
        n = len(re.findall(r"\*\*[^*\n]+\*\*|(?<!\*)\*[^*\n]+\*(?!\*)", testo))
    elif tipo == "sezioni":
        n = len(re.findall(rf"(?im)^\s*{re.escape(regola['marcatore'])} \d+\b", testo))
    elif regola["unita"] == "letter":
        n = testo.casefold().count(regola["valore"].casefold())
    else:
        n = len(re.findall(rf"(?<!\w){re.escape(regola['valore'])}(?!\w)", testo, re.IGNORECASE))
    return OPERATORI[regola["relazione"]](n, regola["n"])


def formula(regola, variante):
    """Riformula il vincolo senza conservare il template della fonte."""
    tipo = regola["tipo"]
    termini = {
        "parole": "words",
        "frasi": "sentences",
        "lista": "Markdown bullets",
        "placeholder": "square-bracket placeholders",
        "paragrafi": "paragraphs",
    }
    if tipo in termini:
        q = f"{regola['relazione']} {regola['n']} {termini[tipo]}"
        frase = (f"Use {q} in the reply.", f"Make the reply use {q}.")[variante]
        if tipo == "paragrafi":
            frase += " Separate adjacent paragraphs with a line containing only ***."
        return frase
    if tipo == "titolo":
        return ("Put the title inside << and >>.", "Enclose your title in << >>.")[variante]
    if tipo == "minuscolo":
        return ("Use lowercase for the entire reply.", "Keep every letter lowercase.")[variante]
    if tipo == "maiuscolo":
        return ("Use uppercase for the entire reply.", "Capitalize every letter.")[variante]
    if tipo == "evidenzia":
        return f"Emphasize {regola['relazione']} {regola['n']} spans using Markdown."
    if tipo == "sezioni":
        return (
            f"Structure the reply in {regola['relazione']} {regola['n']} sections. "
            f"Start the headings with {regola['marcatore']} followed by a number."
        )
    if tipo == "postilla":
        return f"Append a postscript that starts with {regola['valore']!r}."
    if tipo == "fine":
        return f"Close with the exact words {regola['valore']!r} and stop there."
    if tipo == "parole_vietate":
        return f"Leave out the term {regola['valore']!r} entirely."
    if tipo == "parole_obbligatorie":
        return "Work these terms into the reply: " + ", ".join(regola["valori"]) + "."
    return (
        f"Use the {regola['unita']} {regola['valore']!r} {regola['relazione']} "
        f"{regola['n']} times in the reply."
    )


def copia(prompt, risposta):
    """Individua una ripetizione del prompt anziché una risposta."""
    p = preparazione_dati.normalizza(prompt)
    r = preparazione_dati.normalizza(risposta)
    return len(p) >= 8 and (r[:8] == p[:8] or " ".join(p) in " ".join(r))


def prepara(args):
    """Prepara gli split di Smol v3 e controlla le sovrapposizioni con IFEval."""
    from pyarrow import parquet
    from tokenizers import Tokenizer

    for file, sha in (
        (args.smol, SHA_SMOL),
        (args.tokenizer, prepara_split.SHA_TOKENIZER),
        (args.ifeval, valutazione_ifeval.SHA_PROMPT),
    ):
        if riferimenti_base.sha_file(file) != sha:
            raise ValueError(f"SHA-256 inatteso per {file}.")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    fonti = parquet.read_table(args.smol, columns=["messages"])["messages"].to_pylist()
    rng = Random(prepara_split.SEED)
    scarti = Counter()
    candidati = []
    visti = set()
    for i, messaggi in enumerate(fonti):
        if [m["role"] for m in messaggi] != ["user", "assistant"]:
            scarti["turni"] += 1
            continue
        prompt, risposta = (m["content"].strip() for m in messaggi)
        if not (24 <= len(risposta.split()) <= 240) or copia(prompt, risposta):
            scarti["lunghezza_o_copia"] += 1
            continue
        compito, regole = estrai(prompt)
        if not regole or not all(verifica(r, risposta) for r in regole):
            scarti["vincoli"] += 1
            continue
        vincoli = " ".join(formula(r, rng.randrange(2)) for r in regole)
        parti = (compito, vincoli) if rng.random() < 0.6 else (vincoli, compito)
        istruzione = "\n\n".join(parti)
        chiave = preparazione_dati.normalizza(istruzione)
        if chiave in visti or "<|" in istruzione or "<|" in risposta:
            scarti["duplicati_o_delimitatori"] += 1
            continue
        chat = prepara_split.testo_chat(istruzione, "", risposta)
        numero = len(tokenizer.encode(chat, add_special_tokens=False).ids)
        if numero > 768:
            scarti["budget_token"] += 1
            continue
        visti.add(chiave)
        candidati.append(
            {
                "riga": i,
                "id": f"smol-{i}",
                "instruction": istruzione,
                "context": "",
                "response": risposta,
                "regole": regole,
                "sorgente_prompt": prompt,
                "compito": compito,
                "token": numero,
            }
        )

    riferimenti = preparazione_dati.righe_jsonl(args.ifeval)
    # Il compito originale resta soggetto all'audit. Le direttive della fonte
    # vengono riformulate: un frammento di solo formato non identifica il compito.
    compiti_originali = [
        {"id": r["id"], "instruction": r["compito"], "context": "", "response": r["response"]}
        for r in candidati
    ]
    puliti, _ = audit_ifeval.audit_ifeval(compiti_originali, riferimenti)
    ids = {r["id"] for r in puliti}
    finestre = set()
    for riga in riferimenti:
        parole = preparazione_dati.normalizza(riga["prompt"])
        finestre.update(parole[i : i + 8] for i in range(len(parole) - 7))
    dati = []
    for riga in candidati:
        parole = preparazione_dati.normalizza(riga["compito"])
        if riga["id"] in ids and not any(
            parole[i : i + 8] in finestre for i in range(len(parole) - 7)
        ):
            dati.append(riga)
    dati, _ = audit_ifeval.audit_ifeval(dati, riferimenti)
    scarti["sovrapposizione_ifeval"] = len(candidati) - len(dati)
    if len(dati) < 1600:
        raise ValueError(f"Copertura insufficiente ({len(dati)} esempi) per uno studio utile.")
    compiti = [preparazione_dati.normalizza(r["compito"]) for r in dati]
    preparazione_dati.assegna_split(dati, compiti)
    args.output.mkdir(parents=True, exist_ok=True)
    rapporto = {
        "seed": prepara_split.SEED,
        "revisione": REVISIONE,
        "sha256_smol": SHA_SMOL,
        "sha256_ifeval": valutazione_ifeval.SHA_PROMPT,
        "sha256_tokenizer": prepara_split.SHA_TOKENIZER,
        "sha256": {},
        "split": {},
        "scarti": scarti,
    }
    for split in ("train", "dev", "test"):
        righe = [r for r in dati if r["split"] == split]
        if split == "train" and len(righe) > 8200:
            frequenze = Counter(v["tipo"] for r in righe for v in r["regole"])
            righe.sort(key=lambda r: min(frequenze[v["tipo"]] for v in r["regole"]))
            scarti["budget_train"] = len(righe) - 8200
            righe = righe[:8200]
            rng.shuffle(righe)
        file = args.output / f"{split}.jsonl"
        valutazione_ifeval.scrivi_jsonl(file, righe)
        rapporto["sha256"][file.name] = riferimenti_base.sha_file(file)
        conti = Counter(x["tipo"] for r in righe for x in r["regole"])
        token = sum(
            len(
                tokenizer.encode(r["response"] + "<|assistant_end|>", add_special_tokens=False).ids
            )
            for r in righe
        )
        rapporto["split"][split] = {
            "esempi": len(righe),
            "vincoli": conti,
            "token_supervisionati": token,
            "multipli": sum(len(r["regole"]) > 1 for r in righe),
        }
    addestramento_sft.scrivi_json(args.output / "dati.json", rapporto)
    print(json.dumps(rapporto, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for nome in ("smol", "tokenizer", "ifeval", "output"):
        parser.add_argument(f"--{nome}", type=Path, required=True)
    prepara(parser.parse_args())
