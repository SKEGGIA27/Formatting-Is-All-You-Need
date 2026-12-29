"""Cerca sovrapposizioni testuali fra dati di addestramento e benchmark."""

from collections import Counter, defaultdict

from data.scripts import preparazione_dati


def audit_ifeval(righe, prompt):
    """Esclude coincidenze esatte e quasi duplicate dopo normalizzazione."""
    riferimenti = [preparazione_dati.normalizza(riga["prompt"]) for riga in prompt]
    attesi = set(riferimenti)
    trigrammi = [preparazione_dati.trigrammi(testo) for testo in riferimenti]
    indice = defaultdict(list)
    finestre = set()
    for i, testo in enumerate(riferimenti):
        for tri in trigrammi[i]:
            indice[tri].append(i)
        finestre.update(testo[j : j + 12] for j in range(len(testo) - 11))

    def coincide(testo):
        if testo in attesi or any(testo[j : j + 12] in finestre for j in range(len(testo) - 11)):
            return True
        tri = preparazione_dati.trigrammi(testo)
        comuni = Counter(i for t in tri for i in indice.get(t, ()))
        return any(5 * n >= 4 * (len(tri) + len(trigrammi[i]) - n) for i, n in comuni.items())

    pulite = []
    for riga in righe:
        istruzione, contesto, risposta = (
            preparazione_dati.normalizza(riga[k]) for k in ("instruction", "context", "response")
        )
        if not any(map(coincide, (istruzione, contesto, istruzione + contesto, risposta))):
            pulite.append(riga)
    return pulite, len(righe) - len(pulite)
