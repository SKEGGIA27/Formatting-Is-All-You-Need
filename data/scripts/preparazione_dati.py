"""Legge, normalizza e raggruppa esempi per preparare i dataset."""

from collections import Counter, defaultdict
from itertools import chain
import json
from math import ceil
from random import Random
import re
from unicodedata import normalize

from data.scripts.prepara_split import SEED


def righe_jsonl(file):
    """Legge tutte le righe JSONL in ordine."""
    with file.open(encoding="utf-8") as sorgente:
        return [json.loads(riga) for riga in sorgente]


def normalizza(testo):
    """Normalizza Unicode, maiuscole, spazi e punteggiatura per l'audit."""
    return tuple(re.findall(r"\w+", normalize("NFKC", testo).casefold()))


def trigrammi(testo):
    """Restituisce le finestre di tre parole."""
    return set(zip(testo, testo[1:], testo[2:]))


def coppie_simili(testi):
    """Trova coppie con indice di Jaccard di almeno 0,8 sui trigrammi."""
    insiemi = [trigrammi(testo) for testo in testi]
    frequenze = Counter(chain.from_iterable(insiemi))
    indice = defaultdict(list)
    for i, insieme in enumerate(insiemi):
        if not insieme:
            continue
        ordinati = sorted(insieme, key=lambda tri: (frequenze[tri], tri))
        # Due insiemi simili devono condividere un trigramma nei rispettivi prefissi.
        lunghezza = len(insieme) - ceil(0.8 * len(insieme)) + 1
        prefisso = ordinati[:lunghezza]
        candidati = set(chain.from_iterable(indice[tri] for tri in prefisso))
        for j in sorted(candidati):
            altro = insiemi[j]
            if 5 * min(len(altro), len(insieme)) < 4 * max(len(altro), len(insieme)):
                continue
            comuni = len(insieme & altro)
            if 5 * comuni >= 4 * (len(insieme) + len(altro) - comuni):
                yield j, i
        for tri in prefisso:
            indice[tri].append(i)


def assegna_split(righe, compiti):
    """Raggruppa testi equivalenti prima di assegnare train, dev e test."""
    genitori = list(range(len(righe)))

    def radice(i):
        while genitori[i] != i:
            genitori[i] = genitori[genitori[i]]
            i = genitori[i]
        return i

    primi = {}
    for i, testo in enumerate(compiti):
        if testo:
            primo = primi.setdefault(testo, i)
            genitori[radice(i)] = radice(primo)
    for i, j in coppie_simili(compiti):
        genitori[radice(j)] = radice(i)

    gruppi = defaultdict(list)
    for i, riga in enumerate(righe):
        gruppi[radice(i)].append(riga)
    ordine = list(gruppi.values())
    casuale = Random(SEED)
    casuale.shuffle(ordine)
    quota = round(len(righe) * 0.1)
    conteggi = Counter()
    for gruppo in ordine:
        split = "train"
        for candidato in ("dev", "test"):
            if conteggi[candidato] + len(gruppo) <= quota:
                split = candidato
                break
        conteggi[split] += len(gruppo)
        for riga in gruppo:
            riga.update(split=split, gruppo=gruppo[0]["riga"])
    casuale.shuffle(righe)
