# Dataset della soluzione

| Cartella | Addestramento | Validazione | Test |
|---|---:|---:|---:|
| [smol-v3](smol-v3) | 8.200 | 1.242 | 1.242 |
| [formati-v4](formati-v4) | 4.200 | 392 | 392 |

I dati provengono da Smol-Constraints, un sottoinsieme di SmolTalk ([licenza Apache 2.0](LICENSE-APACHE-2.0.txt)).

## Come si arriva ai conteggi finali

### Smol v3
Lo [script di suddivisione](scripts/preparazione_dati.py) tiene insieme i compiti simili e riserva circa il 10% alla validazione e il 10% al test. La suddivisione iniziale produce 9.932 esempi di training. Il [preparatore](scripts/prepara_smol_aperto.py) ne seleziona 8.200 dando priorità ai vincoli meno frequenti. Dev e test restano invariati.

| Train | Dev | Test |
|---:|---:|---:|
| 8.200 | 1.242 | 1.242 |


### Formats v4

Lo [script Formati](scripts/prepara_formati_v4.py) lavora separatamente su ciascuna partizione di v3. Conserva la destinazione del gruppo di origine e applica quote fisse. Il **50/50** descrive la composizione di ciascuna partizione.

| Partizione | Esempi invariati (*replay*) | Esempi adattati | Totale |
|---|---:|---:|---:|
| Train | 2.100 | 7 × 300 | 4.200 |
| Dev | 196 | 7 × 28 | 392 |
| Test | 196 | 7 × 28 | 392 |

Le sette famiglie sono assenza di virgole, virgolette, maiuscolo, JSON, segnaposto, lunghezza e frequenza di una parola. Il [manifest v4](formati-v4/dati.json) riporta i conteggi per famiglia e le impronte dei file v3 di origine. I 196 prompt invariati del test Formats sono presenti anche nel test Smol. Per questo i risultati dei due test si leggono separatamente.

## Legenda dei file dei dataset

Sia per `smol-v3/` sia per `formati-v4/`:

| File | A cosa serve |
|---|---|
| `train.jsonl` | Esempi usati per aggiornare i pesi del modello. |
| `dev.jsonl` | Esempi di validazione usati per scegliere il checkpoint. |
| `test.jsonl` | Esempi tenuti da parte per la valutazione indipendente del modello scelto. |
| `dati.json` | Conteggi, fonti e impronte SHA-256 per verificare l’identità dei tre file. |

Il test Formats comprende 392 coppie distinte e 391 testi di prompt distinti. I confronti usano gli ID degli esempi. La preparazione usa seed 1337 per v3 e 1399 per v4. Il seed del training è 1337 in entrambi gli stadi.

In v3 le direttive sono riformulate e le risposte originali sono controllate rispetto ai vincoli. In v4 il preparatore adatta le risposte quando serve.

[SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk/tree/2c849df362d03e68c3a78d3208e43fd1144b7f07)

## Rigenerazione

Dalla radice del progetto, con le dipendenze CPU in [requirements.txt](../requirements.txt), scaricare le tre fonti alle revisioni fissate. I preparatori ne controllano lo SHA-256 prima di produrre i file. Il secondo stadio usa gli split appena rigenerati dal primo.

```bash
mkdir -p data/sorgenti
curl -fL https://huggingface.co/datasets/HuggingFaceTB/smoltalk/resolve/2c849df362d03e68c3a78d3208e43fd1144b7f07/data/smol-constraints/train-00000-of-00001.parquet -o data/sorgenti/smol-constraints.parquet
curl -fL https://raw.githubusercontent.com/spindro/miniple-challenge/v1.1.0/baselines/validation/tokenizer.json -o data/sorgenti/tokenizer.json
curl -fL https://raw.githubusercontent.com/google-research/google-research/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval/data/input_data.jsonl -o data/sorgenti/input_data.jsonl

python -m data.scripts.prepara_smol_aperto \
  --smol data/sorgenti/smol-constraints.parquet --tokenizer data/sorgenti/tokenizer.json \
  --ifeval data/sorgenti/input_data.jsonl --output analisi/dati-v3
python -m data.scripts.prepara_formati_v4 \
  --origine analisi/dati-v3 --tokenizer data/sorgenti/tokenizer.json \
  --ifeval data/sorgenti/input_data.jsonl --output analisi/dati-v4
diff -r data/smol-v3 analisi/dati-v3
diff -r data/formati-v4 analisi/dati-v4
```

I due confronti devono terminare senza differenze.
