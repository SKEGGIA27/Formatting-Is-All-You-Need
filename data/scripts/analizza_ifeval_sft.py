"""Riassume le transizioni IFEval appaiate e disegna le curve SFT."""

from collections import Counter
import csv
from statistics import median

from data.scripts import preparazione_dati

from miniple import addestramento_sft, valutazione_ifeval


def profilo(righe):
    """Conta il rispetto per vincolo, arresti, lunghezza e copie del prompt."""
    vincoli = Counter()
    superati = Counter()
    copie = promosse_copiate = 0
    for riga in righe:
        vincoli.update(riga["instruction_id_list"])
        superati.update(
            v for v, esito in zip(riga["instruction_id_list"], riga["strict"]) if esito
        )
        prompt = preparazione_dati.normalizza(riga["prompt"])
        testo = preparazione_dati.normalizza(riga["response"])
        inizio = prompt[:8]
        intero = " ".join(prompt)
        copia = bool(inizio) and (testo[: len(inizio)] == inizio or intero in " ".join(testo))
        copie += copia
        promosse_copiate += copia and all(riga["strict"])
    return {
        "prompt": len(righe),
        "strict_pass": sum(all(riga["strict"]) for riga in righe),
        "copia_prompt": copie,
        "promosse_copiate": promosse_copiate,
        "mediana_parole": median(len(riga["response"].split()) for riga in righe),
        "arresti": Counter(riga["motivo_arresto"] for riga in righe),
        "vincoli": {v: {"superati": superati[v], "totale": n} for v, n in sorted(vincoli.items())},
    }


def confronta(cartella, output, *, modello):
    """Scrive le metriche del confronto con il Base."""
    file_base = cartella / "base/valutazioni.jsonl"
    base = preparazione_dati.righe_jsonl(file_base)
    sft = preparazione_dati.righe_jsonl(cartella / modello / "valutazioni.jsonl")
    delta = valutazione_ifeval.differenza_appaiata(sft, base)
    if any(a["prompt"] != b["prompt"] for a, b in zip(base, sft)):
        raise ValueError("I due modelli hanno ricevuto prompt diversi.")
    passaggi = Counter()
    esempi = {"guadagno": [], "regressione": []}
    for a, b in zip(base, sft):
        prima, dopo = all(a["strict"]), all(b["strict"])
        passaggi[f"{int(prima)}→{int(dopo)}"] += 1
        if prima != dopo:
            gruppo = "regressione" if prima else "guadagno"
            esempi[gruppo].append(
                {
                    "key": a["key"],
                    "prompt": a["prompt"],
                    "vincoli": a["instruction_id_list"],
                    "base": a["response"],
                    "sft": b["response"],
                    "base_strict": a["strict"],
                    "sft_strict": b["strict"],
                }
            )
    # Mostra i casi con la risposta SFT più breve per rendere leggibili entrambi gli esiti.
    esempi = {
        nome: sorted(casi, key=lambda x: (len(x["sft"]), x["key"]))[:5]
        for nome, casi in esempi.items()
    }
    addestramento_sft.scrivi_json(
        output / "analisi-ifeval.json",
        {
            "base": profilo(base),
            "sft": profilo(sft),
            "delta": delta,
            "discordanze": passaggi,
            "esempi": esempi,
        },
    )


def curve(file, output):
    """Traccia loss train e dev sul numero effettivo di target supervisionati."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with file.open(encoding="utf-8") as lettore:
        righe = list(csv.DictReader(lettore))
    train = [
        (int(r["token_supervisionati"]), float(r["loss"])) for r in righe if r["fase"] == "train"
    ]
    dev = [(int(r["token_supervisionati"]), float(r["loss"])) for r in righe if r["fase"] == "dev"]
    x, y = zip(*train)
    x_dev, y_dev = zip(*dev)
    x_medie = []
    medie = []
    for inizio in range(0, len(train), 32):
        gruppo = train[inizio : inizio + 32]
        x_medie.append(gruppo[-1][0])
        medie.append(sum(y for _, y in gruppo) / len(gruppo))
    fig, asse = plt.subplots(figsize=(8, 4.2), layout="constrained")
    asse.plot(x, y, color="#a6baba", linewidth=0.6, alpha=0.35, label="Train per batch")
    asse.plot(x_medie, medie, color="#086667", linewidth=1.6, label="Train, media di 32 batch")
    asse.plot(x_dev, y_dev, color="#ad4e20", marker="o", markersize=4, label="Validazione")
    asse.set(xlabel="Token supervisionati cumulativi", ylabel="Cross-entropy (nat/token)")
    asse.grid(axis="y", color="#dde6e7")
    asse.legend(frameon=False)
    fig.savefig(output / "curve-sft.png", dpi=180)
    plt.close(fig)
