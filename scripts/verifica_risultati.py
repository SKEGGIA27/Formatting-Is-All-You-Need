"""Verifica i risultati archiviati o quelli di una nuova esecuzione."""

import argparse
from collections import Counter
import os
from pathlib import Path
import sys

from data.scripts import prepara_smol_aperto
from data.scripts.preparazione_dati import righe_jsonl

from miniple import ritenzione, rtx3090, stadi_sft
from miniple import valutazione_ifeval as ifeval
from miniple.preparazione_sft import codifica, leggi_json
from miniple.riferimenti_base import RADICE, SHA_TOKENIZER, sha_file

REPORT = rtx3090.USCITA
MODELLI = ("base", *rtx3090.STADI)


def confronta(attuale, atteso, nome):
    """Interrompe il controllo alla prima discrepanza, indicando il dato interessato."""
    if attuale != atteso:
        raise ValueError(f"{nome}: risultato diverso da quello archiviato.")


def controlla_ifeval(ufficiale):
    """Ricostruisce le accuratezze e gli intervalli, opzionalmente dalle risposte grezze."""
    cartella = REPORT / "valutazioni/ifeval-01"
    sintesi = leggi_json(cartella / "riepilogo.json")
    if ufficiale:
        percorso = Path(os.environ.get("MINIPLE_IFEVAL_SCORER", rtx3090.BENCHMARK))
        rtx3090.prepara_ifeval(percorso)
        sys.path.insert(0, str(percorso))
        from instruction_following_eval import evaluation_lib

        file = percorso / "instruction_following_eval/data/input_data.jsonl"
        prompt = evaluation_lib.read_prompt_list(str(file))
    righe = {}
    for nome in MODELLI:
        risposte = righe_jsonl(cartella / nome / "risposte.jsonl")
        esiti = righe_jsonl(cartella / nome / "valutazioni.jsonl")
        confronta(len(risposte), ifeval.NUMERO_PROMPT, nome)
        confronta(len({r["key"] for r in risposte}), ifeval.NUMERO_PROMPT, nome)
        for risposta, esito in zip(risposte, esiti, strict=True):
            for campo, valore in risposta.items():
                confronta(valore, esito[campo], f"{nome} {risposta['key']} {campo}")
        if ufficiale:
            confronta(
                [(p.key, p.prompt) for p in prompt],
                [(r["key"], r["prompt"]) for r in risposte],
                nome,
            )
            ricalcolo = ifeval.valuta_risposte(prompt, risposte)
            for riga, attesa in zip(ricalcolo, esiti, strict=True):
                confronta(riga, attesa, f"{nome} prompt {attesa['key']}")
        righe[nome] = esiti
        confronta(ifeval.punteggi(esiti), sintesi["punteggi"][nome], nome)
        print(nome, sum(all(r["strict"]) for r in esiti), "/", ifeval.NUMERO_PROMPT)
    for a, b in ifeval.CONFRONTI:
        chiave = f"{a}-{b}"
        confronta(
            ifeval.differenza_appaiata(righe[a], righe[b]),
            sintesi["strict_prompt_level"][chiave],
            chiave,
        )
    return sintesi


def controlla_split(stadio, split, pesi):
    """Verifica copertura, checkpoint e rubrica di ogni risposta locale."""
    dev = split == "dev"
    cartella = REPORT / stadio / "valutazioni" / split
    sintesi = leggi_json(cartella / ("selezione.json" if dev else "confronto.json"))
    file = RADICE / "data" / stadio / f"{split}.jsonl"
    confronta(sha_file(file), sintesi[f"sha256_{split}"], stadio)
    casi = righe_jsonl(file)
    confronta(len({r["id"] for r in casi}), len(casi), stadio)
    if dev:
        iniziale = "base" if stadio == "smol-v3" else "smol-v3"
        nomi = {iniziale, "epoca-1", "epoca-2"}
        confronta(stadi_sft.scegli_epoca(sintesi["risultati"]), sintesi["scelto"], stadio)
        confronta(sintesi["sha256"], pesi[stadio], stadio)
        if stadio == "formati-v4":
            esiti = sintesi["risultati"]
            if esiti[sintesi["scelto"]]["passano"] <= esiti[iniziale]["passano"]:
                raise ValueError("Formati v4 non supera v3 sul dev.")
    else:
        altro = "smol-v3" if stadio == "formati-v4" else "formati-v4"
        nomi = {"base", "sft", altro}
    confronta(set(sintesi["risultati"]), nomi, f"{stadio} {split}")
    totali = Counter(r.get("famiglia_v4", "smol") for r in casi)
    metriche = {}
    for nome, report in sintesi["risultati"].items():
        salvate = righe_jsonl(cartella / f"{nome}.jsonl")
        confronta(report["totale"], len(casi), f"{stadio} {split} {nome}")
        impronte = {r["sha256_checkpoint"] for r in salvate}
        if nome in pesi:
            confronta(impronte, {pesi[nome]}, nome)
        elif nome == "sft" or nome == sintesi["scelto"]:
            confronta(impronte, {pesi[stadio]}, nome)
        else:
            confronta(len(impronte), 1, nome)
        metriche[nome] = []
        famiglie = Counter()
        for caso, riga in zip(casi, salvate, strict=True):
            testo = riga["response"]
            chiave = caso["id"]
            confronta((riga["key"], riga["prompt"]), (chiave, caso["instruction"]), chiave)
            vincoli = [prepara_smol_aperto.verifica(regola, testo) for regola in caso["regole"]]
            copia = prepara_smol_aperto.copia(caso["instruction"], testo)
            passa = all(vincoli) and not copia and len(testo.split()) >= 16
            confronta(
                (passa, vincoli, copia), (riga["passa"], riga["vincoli"], riga["copia"]), chiave
            )
            if passa:
                famiglie[caso.get("famiglia_v4", "smol")] += 1
            metriche[nome].append({"key": chiave, "strict": [passa]})
        confronta(dict(famiglie), report["passano_per_famiglia"], nome)
        confronta(sum(famiglie.values()), report["passano"], nome)
        confronta(sum(all(r["vincoli"]) for r in salvate), report["tutti_vincoli"], nome)
        confronta(dict(totali), report["totale_per_famiglia"], nome)
        print(stadio, split, nome, report["passano"], "/", len(casi))
    if dev:
        return sintesi
    confronti = [("sft", "base", "delta")]
    if "smol-v3" in metriche:
        confronti.append(("sft", "smol-v3", "delta_v3"))
    if "formati-v4" in metriche:
        confronti.extend([("formati-v4", "base", "delta_v4_base"),
                          ("formati-v4", "sft", "delta_v4_v3")])
    for a, b, chiave in confronti:
        confronta(ifeval.differenza_appaiata(metriche[a], metriche[b]), sintesi[chiave], chiave)
    return sintesi


def controlla_token(file):
    """Ricodifica i sei split e confronta token e target con manifest e training."""
    from tokenizers import Tokenizer

    confronta(sha_file(file), SHA_TOKENIZER, "tokenizer")
    tokenizer = Tokenizer.from_file(str(file))
    for stadio in rtx3090.STADI:
        dati = RADICE / "data" / stadio
        manifest = leggi_json(dati / "dati.json")
        for split in ("train", "dev", "test"):
            righe = righe_jsonl(dati / f"{split}.jsonl")
            esempi = codifica(righe, tokenizer)
            target = sum(len(e.risposta_ids) for e in esempi)
            conti = manifest["split"][split]
            confronta(
                (len(righe), target), (conti["esempi"], conti["token_supervisionati"]), split
            )
            if split == "train":
                run = leggi_json(REPORT / stadio / "esecuzioni/finale/run.json")
                confronta(2 * sum(len(e.input_ids) for e in esempi), run["token_input"], stadio)
                confronta(2 * target, run["token_supervisionati"], stadio)
            print(stadio, split, len(righe), "esempi,", target, "target")


def main():
    """Verifica i file archiviati senza generare nuove risposte."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ufficiale", action="store_true", help="Riesegue lo scorer Google")
    parser.add_argument(
        "--tokenizer", type=Path, help="Ricodifica tutti i dati con il tokenizer del corso"
    )
    global REPORT
    parser.add_argument("--archivio", action="store_true", help="Verifica i risultati in reports/rtx3090")
    args = parser.parse_args()
    if args.archivio:
        REPORT = RADICE / "reports/rtx3090"
    rtx3090.verifica_protocollo()
    sintesi = leggi_json(REPORT / "riepilogo.json")
    confronta(controlla_ifeval(args.ufficiale), sintesi["ifeval"], "IFEval")
    run = leggi_json(REPORT / "valutazioni/ifeval-01/run.json")
    modelli = run["configurazione"]["checkpoints"]
    pesi = {nome: modelli[nome]["sha256"] for nome in MODELLI}
    confronta(pesi["base"], rtx3090.SHA_BASE, "base")
    for stadio in rtx3090.STADI:
        controlla_split(stadio, "dev", pesi)
        test = controlla_split(stadio, "test", pesi)
        confronta(test, sintesi[stadio], stadio)
    for nome in MODELLI:
        scheda = leggi_json(REPORT / f"valutazioni/ritenzione/{nome}.json")
        confronta(
            (scheda["zero_shot"], scheda["truncated_requests"], scheda["limit"]),
            (True, 0, None),
            nome,
        )
        confronta(scheda["sha256_checkpoint"], pesi[nome], nome)
        for prova, metrica in ritenzione.METRICHE.items():
            confronta(scheda["results"][prova]["sample_len"], ritenzione.CASI[prova], prova)
            valore = scheda["results"][prova][metrica + ",none"]
            confronta(valore, sintesi["ritenzione"][nome][prova], prova)
    if args.tokenizer:
        controlla_token(args.tokenizer)
    print("Controlli completati.")


if __name__ == "__main__":
    main()
