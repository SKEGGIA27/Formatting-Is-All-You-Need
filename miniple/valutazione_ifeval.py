"""Genera e valuta le risposte di Base, Smol v3 e Formats v4 sul benchmark IFEval."""

import json
from random import Random, getstate, seed, setstate
from statistics import quantiles

from data.scripts.prepara_split import SEED, SHA_TOKENIZER
from data.scripts.preparazione_dati import righe_jsonl

from miniple import addestramento_sft, riferimenti_base

REVISIONE = "e6890f85757dd84e27ca6df2dd30651dafad28e0"
SHA_PROMPT = "67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49"
NUMERO_PROMPT = 541
CONFRONTI = (("smol-v3", "base"), ("formati-v4", "base"), ("formati-v4", "smol-v3"))
CONTESTO = 2048
LIMITE_GENERAZIONE = 1536
TEMPLATE = "<|bos|><|user_start|>{prompt}<|user_end|><|assistant_start|>"
TERMINATORI = ("<|assistant_end|>", "<|bos|>")
RICAMPIONAMENTI = 10000


def codifica_prompt(tokenizer, prompt, *, limite_nuovi_token=LIMITE_GENERAZIONE):
    """Codifica il turno utente senza modificare il testo originale del benchmark."""
    ids = tokenizer.encode(TEMPLATE.format(prompt=prompt), add_special_tokens=False).ids
    limite = min(limite_nuovi_token, CONTESTO - len(ids))
    if limite < 1:
        raise ValueError("Il prompt IFEval supera il contesto disponibile.")
    return ids, limite


def carica_generatore(file_pesi, *, weights_only=True):
    """Carica il checkpoint per la generazione greedy con cache KV."""
    from inference import KVGenerator
    from model import MiniPLE, MiniPLEConfig
    import torch

    stato = torch.load(file_pesi, map_location="cpu", weights_only=weights_only)
    cfg = MiniPLEConfig.from_checkpoint(stato["model_config"])
    cfg.attn_backend = "flash"
    cfg.gradient_checkpointing = False
    modello = MiniPLE(cfg)
    modello.load_state_dict(stato["model"], strict=True)
    del stato
    modello.to(device="cuda", dtype=torch.bfloat16).eval()
    generatore = KVGenerator(modello, temperature=0, compile_decode=False)
    generatore.prepare()
    return generatore


def genera_risposta(generatore, tokenizer, prompt, *, limite_nuovi_token=LIMITE_GENERAZIONE):
    """Genera greedy con la cache KV del corso e si ferma al primo delimitatore."""
    import torch

    ids, limite = codifica_prompt(tokenizer, prompt, limite_nuovi_token=limite_nuovi_token)
    stop = {tokenizer.token_to_id(t): t for t in TERMINATORI}
    device = generatore.token.device
    risposta = []
    with torch.inference_mode():
        generatore.lengths.zero_()
        for i in range(0, len(ids), generatore.prefill_chunk_size):
            chunk = ids[i : i + generatore.prefill_chunk_size]
            logits = generatore.model.forward_cached(
                torch.tensor([chunk], device=device), generatore.cache, generatore.lengths
            )
        generatore.token.copy_(logits.argmax(dim=-1, keepdim=True))

        # Legge pochi token alla volta per limitare le sincronizzazioni con la GPU.
        blocco = torch.empty(16, dtype=torch.long, device=device)
        for i in range(limite):
            posizione = i % len(blocco)
            blocco[posizione].copy_(generatore.token.reshape(()))
            if posizione == len(blocco) - 1 or i == limite - 1:
                for token in blocco[: posizione + 1].tolist():
                    if token in stop:
                        return tokenizer.decode(risposta, skip_special_tokens=False), stop[token]
                    risposta.append(token)
            if i + 1 < limite:
                generatore.graph.replay()
    motivo = "limite_contesto" if len(ids) + limite == CONTESTO else "limite_nuovi_token"
    return tokenizer.decode(risposta, skip_special_tokens=False), motivo


def scrivi_jsonl(file, righe):
    """Salva le risposte in JSONL con una sostituzione atomica."""
    tmp = file.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as output:
        for riga in righe:
            output.write(json.dumps(riga, ensure_ascii=False) + "\n")
    tmp.replace(file)


def risposte_salvate(file, prompt):
    """Legge il prefisso già generato e verifica l'abbinamento con i prompt."""
    if not file.exists():
        return []
    righe = righe_jsonl(file)
    if len(righe) > len(prompt) or any(
        (r["key"], r["prompt"]) != atteso for r, atteso in zip(righe, prompt)
    ):
        raise ValueError(f"Risposte incompatibili con i prompt in {file}.")
    return righe


def valuta_risposte(prompt, risposte):
    """Applica i controlli ufficiali strict e loose e conserva gli esiti per istruzione."""
    from instruction_following_eval import evaluation_lib
    from langdetect import DetectorFactory

    DetectorFactory.seed = SEED
    per_prompt = {riga["prompt"]: riga["response"] for riga in risposte}
    risultati = []
    stato = getstate()
    seed(SEED)
    try:
        for esempio, riga in zip(prompt, risposte):
            # Il checker ufficiale può scegliere argomenti casuali per metadati anomali.
            stato_prompt = getstate()
            strict = evaluation_lib.test_instruction_following_strict(esempio, per_prompt)
            setstate(stato_prompt)
            loose = evaluation_lib.test_instruction_following_loose(esempio, per_prompt)
            risultati.append({
                **riga,
                "instruction_id_list": esempio.instruction_id_list,
                "strict": strict.follow_instruction_list,
                "loose": loose.follow_instruction_list,
            })
    finally:
        setstate(stato)
    return risultati


def punteggi(righe):
    """Restituisce le quattro accuratezze IFEval come frazioni."""
    accuratezze = {}
    for modo in ("strict", "loose"):
        esiti = [riga[modo] for riga in righe]
        accuratezze[modo] = {
            "prompt_level": sum(all(vincoli) for vincoli in esiti) / len(esiti),
            "instruction_level": sum(map(sum, esiti)) / sum(map(len, esiti)),
        }
    return accuratezze


def differenza_appaiata(sinistra, destra):
    """Stima differenza strict per prompt e intervallo bootstrap al 95% in punti percentuali."""
    if [r["key"] for r in sinistra] != [r["key"] for r in destra]:
        raise ValueError("Gli ID dei prompt IFEval devono coincidere nello stesso ordine.")
    differenze = [int(all(a["strict"])) - int(all(b["strict"])) for a, b in zip(sinistra, destra)]
    n = len(differenze)
    casuale = Random(SEED)
    campioni = [100 * sum(casuale.choices(differenze, k=n)) / n for _ in range(RICAMPIONAMENTI)]
    limiti = quantiles(campioni, n=40, method="inclusive")
    return {"differenza_pp": 100 * sum(differenze) / n, "ic95_pp": [limiti[0], limiti[-1]]}


def esegui(radice, benchmark, versione, *, pesi):
    """Valuta i modelli su IFEval ripartendo dalle risposte già salvate."""
    from instruction_following_eval import evaluation_lib
    from tokenizers import Tokenizer
    import torch

    file_prompt = benchmark / "instruction_following_eval/data/input_data.jsonl"
    if riferimenti_base.sha_file(file_prompt) != SHA_PROMPT:
        raise ValueError("Lo SHA-256 dei prompt non coincide con la revisione IFEval fissata.")
    prompt = evaluation_lib.read_prompt_list(str(file_prompt))
    if (
        len(prompt) != NUMERO_PROMPT
        or len({p.key for p in prompt}) != NUMERO_PROMPT
        or len({p.prompt for p in prompt}) != NUMERO_PROMPT
    ):
        raise ValueError(f"Sono richiesti {NUMERO_PROMPT} prompt IFEval con ID distinti.")

    richieste = [(p.key, p.prompt) for p in prompt]
    tokenizer_file = radice / "condivisi/tokenizer.json"
    if riferimenti_base.sha_file(tokenizer_file) != SHA_TOKENIZER:
        raise ValueError("Lo SHA-256 del tokenizer non coincide con quello della release.")
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    cartella = radice / "valutazioni" / "ifeval-01"
    cartella.mkdir(parents=True, exist_ok=True)
    scheda = cartella / "run.json"
    config = {
        "checkpoints": {k: {"percorso": str(p), "sha256": h} for k, (p, h) in pesi.items()},
        "revisione_ifeval": REVISIONE, "sha256_prompt": SHA_PROMPT,
        "revisione_miniple": riferimenti_base.REVISIONE, "sha256_tokenizer": SHA_TOKENIZER,
        "template": TEMPLATE, "decodifica": "greedy", "contesto": CONTESTO,
        "max_nuovi_token": LIMITE_GENERAZIONE, "stop": list(TERMINATORI), "seed": SEED,
        "ricampionamenti_bootstrap": RICAMPIONAMENTI,
        "precisione": "BF16", "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
        "sha256_sorgenti": versione["sha256_sorgenti"],
    }
    if scheda.exists():
        precedente = json.loads(scheda.read_text(encoding="utf-8"))
        if precedente["configurazione"] != config:
            raise ValueError(f"Configurazione diversa per {cartella.name}. Usa una nuova cartella di esecuzione.")
    run = {**versione, "configurazione": config, "stato": "in_corso"}
    addestramento_sft.scrivi_json(scheda, run)

    risultati = {}
    try:
        for nome, (file_pesi, _) in pesi.items():
            output = cartella / nome
            output.mkdir(exist_ok=True)
            file_risposte = output / "risposte.jsonl"
            risposte = risposte_salvate(file_risposte, richieste)
            if len(risposte) < len(prompt):
                # Il checkpoint Base verificato contiene anche gli stati originali di training.
                generatore = carica_generatore(file_pesi, weights_only=nome != "base")
                for esempio in prompt[len(risposte):]:
                    risposta, arresto = genera_risposta(generatore, tokenizer, esempio.prompt)
                    risposte.append({
                        "key": esempio.key, "prompt": esempio.prompt, "response": risposta,
                        "motivo_arresto": arresto,
                    })
                    if len(risposte) % 16 == 0 or len(risposte) == len(prompt):
                        scrivi_jsonl(file_risposte, risposte)
                        print(f"{nome}: {len(risposte)}/{len(prompt)} risposte", flush=True)
                del generatore
            risultati[nome] = valuta_risposte(prompt, risposte)
            scrivi_jsonl(output / "valutazioni.jsonl", risultati[nome])

        summary = {
            "prompt": len(prompt),
            "punteggi": {k: punteggi(v) for k, v in risultati.items()},
            "strict_prompt_level": {
                f"{a}-{b}": differenza_appaiata(risultati[a], risultati[b])
                for a, b in CONFRONTI
            },
        }
        addestramento_sft.scrivi_json(cartella / "riepilogo.json", summary)
        run["stato"] = "completato"
        addestramento_sft.scrivi_json(scheda, run)
        return summary
    except Exception as errore:
        run.update(stato="interrotto", motivo=str(errore))
        addestramento_sft.scrivi_json(scheda, run)
        raise
