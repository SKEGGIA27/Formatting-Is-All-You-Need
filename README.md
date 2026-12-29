# MiniPLE Challenge · Traccia E

**Formatting Is All You Need** — Foundations of Data Science, Sapienza Università di Roma

- Luca Orlandi · <orlandi.2356330@studenti.uniroma1.it>
- Giacomo Pace · <pace.1998715@studenti.uniroma1.it>
- Davide Muscillo · <dvd.muscillo@gmail.com>
- Tommaso Politano’ · <Politano.2147006@studenti.uniroma1.it>


Abbiamo studiato se due fasi di fine-tuning supervisionato migliorano la capacità di MiniPLE di seguire istruzioni con più vincoli. **Smol v3** parte da MiniPLE Base 50B e usa 8.200 esempi di Smol-Constraints. **Formats v4** prosegue dai pesi di v3 con 2.100 esempi invariati e 2.100 adattati a sette famiglie di vincoli.

Il checkpoint finale della [Traccia E](https://github.com/spindro/miniple-challenge/blob/v1.1.0/docs/TRACKS.md#e-instruction-tune-the-50b-base-model) è Formats v4, epoca 2, passo 526 (`models/formati-v4-epoca-2.pt`, escluso da Git). Nei nomi di file e cartelle lo stadio si chiama `formati-v4`.

**[Paper del progetto (PDF)](report-finale/GottaTrainEmAll-TrackE-Paper.pdf)** · **[Presentazione (PPTX)](report-finale/presentazione.pptx)**

## Risultati su una RTX 3090

| Test | MiniPLE Base | Smol v3 | Formats v4 |
|---|---:|---:|---:|
| Smol | 25/1.242 | 787/1.242 | **819/1.242** |
| Formats | 10/392 | 156/392 | **232/392** |
| IFEval strict per prompt | 117/541 | 101/541 | **124/541** |
| IFEval strict per vincolo | 286/834 | 245/834 | 275/834 |
| HellaSwag (acc_norm) | 39,23% | 39,38% | 39,68% |
| PIQA (acc) | 67,95% | 67,85% | 67,08% |
| ARC-Easy (acc) | 58,38% | 55,85% | 53,16% |
| ARC-Challenge (acc_norm) | 27,65% | 30,97% | 30,20% |

## Dati e codice

> **[README dati — Preparazione e rigenerazione dei dataset](data/README.md)**
>
> **[README risultati — Esperimenti, metriche e ore GPU](reports/README.md)**
>
> **[Registro degli esperimenti (CSV)](registro_esperimenti/registro_esperimenti.csv)**
>
> **[Paper del progetto (PDF)](report-finale/GottaTrainEmAll-TrackE-Paper.pdf)**

| Percorso | Contenuto |
|---|---|
| [report-finale/](report-finale/) | [Paper in PDF](report-finale/GottaTrainEmAll-TrackE-Paper.pdf), [sorgente LaTeX](report-finale/main.tex) e [presentazione](report-finale/presentazione.pptx) |
| [data/](data/) | Dataset, partizioni e script di preparazione |
| [miniple/](miniple/) | Addestramento, valutazione e inferenza |
| [reports/](reports/) | Risultati sperimentali, metriche e grafici |
| [scripts/](scripts/) | Verifica dei risultati e generazione dei grafici |
| [models/SHA256SUMS](models/SHA256SUMS) | Impronte dei checkpoint |
| [tests/](tests/) | Test del protocollo, dei dati e dei risultati |

## Verifica su CPU

Per verificare i risultati archiviati senza scaricare i pesi, eseguire i seguenti comandi dalla radice del progetto con Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
bash avvia_3090.sh --verifica
python -m scripts.verifica_risultati --archivio
```

## Protocollo sperimentale

Entrambi gli stadi usano il tokenizer di MiniPLE Base, lo stesso [formato della chat](data/scripts/prepara_split.py), AdamW, due epoche, seed 1337 e batch effettivo di 16 esempi. La [loss](miniple/codifica_dati.py) si calcola solo sulla risposta dell’assistente e sul token di fine risposta.

| Stadio | Train / dev / test | LR massimo | Checkpoint scelto |
|---|---|---:|---|
| Smol v3 | 8.200 / 1.242 / 1.242 | 6e−5 | Epoca 2, passo 1.026 |
| Formats v4 | 4.200 / 392 / 392 | 3e−5 | Epoca 2, passo 526 |

La [selezione](miniple/stadi_sft.py) privilegia il checkpoint con più risposte conformi in validazione. A parità di risultati prevale la cross-entropy più bassa, poi l’epoca precedente.

## Addestramento e valutazione completa

Servono Linux x86_64, una sola NVIDIA GeForce RTX 3090 da 24 GB, driver compatibili con CUDA 12.8 e accesso a Internet.

```bash
bash avvia_3090.sh
```

Lo script prepara l’ambiente, addestra Smol v3 e Formats v4 e valuta tutti e tre i modelli. I risultati vengono salvati in `analisi/rtx3090/`.

## Checkpoint e inferenza

Scaricare il [checkpoint Formats v4, epoca 2, passo 526](https://github.com/SKEGGIA27/Formatting-Is-All-You-Need/releases/download/v1.0.0/formati-v4-epoca-2.pt) dalla [release v1.0.0](https://github.com/SKEGGIA27/Formatting-Is-All-You-Need/releases/tag/v1.0.0) e salvarlo in `models/`. Per il download da terminale, eseguire dalla radice del progetto il seguente comando.

```bash
curl -fL https://github.com/SKEGGIA27/Formatting-Is-All-You-Need/releases/download/v1.0.0/formati-v4-epoca-2.pt -o models/formati-v4-epoca-2.pt
```

Verificare lo SHA-256 prima di caricare il modello.

```bash
(cd models && grep '  formati-v4-epoca-2[.]pt$' SHA256SUMS | sha256sum -c -)
```

L’inferenza richiede Linux x86_64, Python 3.12, Git e una GPU NVIDIA compatibile con BF16, FlashAttention e CUDA 12.8.

Per utilizzare il checkpoint senza ripetere l’addestramento, preparare l’ambiente e i sorgenti ufficiali dalla radice del progetto. Saltare questo passaggio se la pipeline ha già configurato l’ambiente e scaricato i sorgenti.

```bash
python3.12 -m venv .venv-3090
source .venv-3090/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0
python -m pip install tokenizers==0.22.1 einops==0.8.2 numpy==2.2.6
python -m pip install --no-deps 'https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post1/flash_attn-2.8.3.post1%2Bcu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl'
git clone --depth 1 --branch v1.1.0 https://github.com/spindro/miniple-challenge.git analisi/miniple-challenge
```

Attivare l’ambiente e generare una risposta con il checkpoint verificato.

```bash
source .venv-3090/bin/activate
python -m miniple.chat --limite 384 'List three benefits of recycling.'
```

## Grafici

```bash
python -m scripts.grafici             # Risultati archiviati
python -m scripts.grafici --completa  # Dopo una nuova esecuzione su GPU
```
