"""Genera le curve di training e i grafici di valutazione della RTX 3090."""

import argparse
import csv
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from miniple.preparazione_sft import leggi_json
from miniple.riferimenti_base import RADICE

REPORT = RADICE / "reports/rtx3090"
NOMI = ("Base", "Smol v3", "Formati v4")
MODELLI = ("base", "smol-v3", "formati-v4")
COLORI = ("#46647E", "#6955B6", "#00796B")
BLU, VERDE = COLORI[0], COLORI[2]
SCURO, ROSSO = "#112E42", "#BC462C"
plt.rcParams.update(
    {
        "font.size": 14,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "text.color": SCURO,
        "xtick.color": SCURO,
        "ytick.color": SCURO,
        "axes.labelcolor": SCURO,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.axisbelow": True,
    }
)


def pagina(titolo, nota):
    """Imposta una tavola 16:9 con titolo e legenda delle unità."""
    fig, ax = plt.subplots(figsize=(13.6, 7.65))
    fig.subplots_adjust(left=0.095, right=0.96, bottom=0.15, top=0.75)
    fig.text(
        0.055,
        0.91,
        "MINIPLE     /     TRACCIA E                                      RTX 3090",
        color=VERDE,
        size=13,
        weight="bold",
    )
    fig.text(0.053, 0.825, titolo, weight="bold", size=24)
    fig.text(0.055, 0.046, nota, color=BLU, size=13)
    ax.grid(axis="y", color="#DEE7EB")
    return fig, ax


def salva(fig, nome):
    """Salva il grafico in formato PNG."""
    fig.savefig(REPORT / "grafici" / f"{nome}.png", dpi=180)
    plt.close(fig)


def barre(nome, titolo, nota, righe, decimali, unita):
    """Confronta serie con la stessa unità, mantenendo lo zero come origine."""
    fig, ax = pagina(titolo, nota)
    fig.subplots_adjust(top=0.68)
    larghezza = 0.78 / len(NOMI)
    for i, etichetta in enumerate(NOMI):
        x = [j + larghezza * (i - (len(NOMI) - 1) / 2) for j in range(len(righe))]
        y = [r[i + 1] for r in righe]
        gruppo = ax.bar(x, y, larghezza * 0.92, color=COLORI[i], label=etichetta)
        valori = [f"{v:.{decimali}f}".replace(".", ",") for v in y]
        ax.bar_label(gruppo, labels=valori, padding=5, fontsize=13, weight="bold")
    ax.set_xticks(range(len(righe)), [r[0] for r in righe])
    ax.set_ylabel(unita, labelpad=9)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.015), ncol=3, frameon=False, borderaxespad=0)
    salva(fig, nome)


def curve(stadio):
    """Traccia CE per token di risposta e indica il confine tra le epoche."""
    file = REPORT / stadio / "esecuzioni/finale/metriche.csv"
    with file.open() as f:
        dati = list(csv.DictReader(f))
    train = [r for r in dati if r["fase"] == "train"]
    dev = [r for r in dati if r["fase"] == "dev"]
    nome = NOMI[MODELLI.index(stadio)]
    fig, ax = pagina(
        nome + "   /   Errore durante le due epoche",
        "La linea tratteggiata divide le epoche. La scelta dei pesi privilegia le risposte conformi in validazione.",
    )
    ax.set_ylabel("Errore medio (nat/token)")
    ax.set_xlabel("Token di risposta supervisionati, cumulativi")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:,.0f}".replace(",", ".")))
    ax.plot(
        [int(r["token_supervisionati"]) for r in train],
        [float(r["loss"]) for r in train],
        alpha=0.22,
        color=BLU,
        lw=1,
    )
    gruppi = [train[i : i + 32] for i in range(0, len(train), 32)]
    ax.plot(
        [int(g[-1]["token_supervisionati"]) for g in gruppi],
        [mean(float(r["loss"]) for r in g) for g in gruppi],
        color=VERDE,
        lw=3,
        label="Train · media ogni 32 passi",
    )
    ax.plot(
        [int(r["token_supervisionati"]) for r in dev],
        [float(r["loss"]) for r in dev],
        "o-",
        color=ROSSO,
        lw=2.5,
        ms=8,
        label="Validazione",
    )
    ax.axvline(int(dev[3]["token_supervisionati"]), ls="--", color=SCURO)
    fig.subplots_adjust(top=0.68, bottom=0.18)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2)
    salva(fig, "curva-" + stadio)


def famiglie(test):
    """Mostra i conteggi esatti sul test v4, inclusi i gruppi più piccoli."""
    totali = test["base"]["totale_per_famiglia"]
    fig, ax = pagina(
        "Formati v4   /   Dove cambiano le risposte",
        "Casi conformi sul totale di ogni famiglia. I gruppi piccoli descrivono questi esempi e hanno elevata incertezza.",
    )
    ax.set_axis_off()
    nomi = ["Famiglia", *NOMI]
    celle = []
    for chiave, totale in totali.items():
        nome = chiave.replace("_", " ").capitalize().replace("json", "JSON")
        riga = [nome]
        for modello in ("base", "smol-v3", "sft"):
            successi = test[modello]["passano_per_famiglia"].get(chiave, 0)
            riga.append(f"{successi} / {totale}")
        celle.append(riga)
    table = ax.table(
        cellText=celle,
        colLabels=nomi,
        cellLoc="center",
        bbox=[0, 0, 1, 1],
        colWidths=[0.34, 0.22, 0.22, 0.22],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(15)
    for (i, j), cella in table.get_celld().items():
        cella.set_edgecolor("white")
        if i == 0:
            cella.set_facecolor([SCURO, *COLORI][j])
            cella.set_text_props(color="white", weight="bold")
        else:
            cella.set_facecolor("#E1F3EE" if j == 3 else ("#EDF2F5" if i % 2 else "#F7F9FA"))
    salva(fig, "famiglie")


def intervalli(sintesi):
    """Visualizza le differenze appaiate in punti percentuali con IC al 95%."""
    fig, ax = pagina(
        "IFEval   /   Quanto è precisa la stima?",
        "Intervalli al 95% da 10.000 ricampionamenti degli stessi prompt. La linea verticale indica differenza zero.",
    )
    fig.subplots_adjust(left=0.235, right=0.93, bottom=0.19, top=0.735)
    ax.grid(False)
    ax.axvline(0, color=BLU, ls="--")
    etichette = []
    for i, (a, b) in enumerate([(2, 0), (2, 1), (1, 0)]):
        etichette.append(f"{NOMI[a]} − {NOMI[b]}")
        dato = sintesi[MODELLI[a] + "-" + MODELLI[b]]
        basso, alto = dato["ic95_pp"]
        d = dato["differenza_pp"]
        colore = VERDE if basso > 0 else BLU
        ax.errorbar(
            d, -i, xerr=[[d - basso], [alto - d]], fmt="o", color=colore, ms=10, lw=3, capsize=8
        )
        ax.text(
            d,
            0.21 - i,
            f"{d:+.2f}  [{basso:+.2f} ; {alto:+.2f}]".replace(".", ","),
            ha="center",
            weight="bold",
            color=colore,
        )
    ax.set_yticks([0, -1, -2], etichette)
    ax.set(
        xlim=(-9, 9),
        ylim=(-2.33, 0.6),
        xlabel="Differenza in punti percentuali · strict per prompt",
    )
    salva(fig, "intervalli")


def main():
    """Genera tutte le figure, con lo stesso ordine dei modelli e gli stessi colori."""
    global REPORT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--completa", action="store_true", help="Usa la nuova run in analisi")
    if parser.parse_args().completa:
        REPORT = RADICE / "analisi/rtx3090"
    (REPORT / "grafici").mkdir(exist_ok=True)
    ris = leggi_json(REPORT / "riepilogo.json")
    for stadio in MODELLI[1:]:
        curve(stadio)
    punteggi = ris["ifeval"]["punteggi"]
    righe = []
    for modo in ("strict", "loose"):
        for livello, unita in (("prompt_level", "prompt"), ("instruction_level", "vincolo")):
            righe.append(
                [
                    modo.capitalize() + " · " + unita,
                    *[100 * punteggi[m][modo][livello] for m in MODELLI],
                ]
            )
    barre(
        "ifeval",
        "IFEval   /   Richieste intere e singoli vincoli",
        "541 prompt con 834 vincoli. Strict controlla il testo originale. Loose ammette alcune varianti di formattazione.",
        righe,
        decimali=1,
        unita="Accuratezza (%)",
    )
    famiglie(ris["formati-v4"]["risultati"])
    righe = []
    for k, n in zip(
        ("hellaswag", "piqa", "arc_easy", "arc_challenge"),
        ("HellaSwag", "PIQA", "ARC-Easy", "ARC-Challenge"),
    ):
        righe.append([n, *[100 * ris["ritenzione"][m][k] for m in MODELLI]])
    barre(
        "ritenzione",
        "Capacità generali   /   Confronto sui quattro benchmark",
        "Valutazione senza esempi. Accuratezza normalizzata per HellaSwag e ARC-Challenge, standard per PIQA e ARC-Easy.",
        righe,
        decimali=1,
        unita="Accuratezza (%)",
    )
    intervalli(ris["ifeval"]["strict_prompt_level"])


if __name__ == "__main__":
    main()
