# Risultati sperimentali

I risultati su RTX 3090 confrontano MiniPLE Base, Smol v3 e Formats v4.

## Contenuto di `rtx3090/`

| Percorso | Contenuto |
|---|---|
| [esecuzione.log](rtx3090/esecuzione.log) | Log della pipeline sulla RTX 3090. |
| [result.json](rtx3090/result.json) | Scheda riassuntiva della run (configurazione, tempi, limiti, ambiente). |
| [riepilogo.json](rtx3090/riepilogo.json) | Metriche aggregate di tutti e tre i modelli. |
| [versione.json](rtx3090/versione.json), [dipendenze.txt](rtx3090/dipendenze.txt) | Revisione e hash dei sorgenti, pacchetti Python della macchina GPU. |
| [smol-v3/](rtx3090/smol-v3/), [formati-v4/](rtx3090/formati-v4/) | Prove preliminari (`esecuzioni/prova/`), metriche per passo (`esecuzioni/finale/`), selezione epoca (`valutazioni/dev/selezione.json`), confronti sui test (`valutazioni/test/confronto.json`) e risposte JSONL. |
| [valutazioni/ifeval-01/](rtx3090/valutazioni/ifeval-01/) | Generazioni e verifiche *strict*/*loose* su 541 prompt IFEval, con [protocollo](rtx3090/valutazioni/ifeval-01/run.json) e [scorer Google](https://github.com/google-research/google-research/tree/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval). |
| [valutazioni/ritenzione/](rtx3090/valutazioni/ritenzione/) | Risultati zero-shot su HellaSwag, PIQA, ARC-Easy e ARC-Challenge (15.428 quesiti). |
| [grafici/](rtx3090/grafici/) | Curve di training, risultati per famiglia, IFEval, intervalli di confidenza e capacità generali. |

Nei file di test, la chiave `sft` indica Smol v3 in `smol-v3/` e Formats v4 in `formati-v4/`. Il campo `passano` applica la rubrica completa (tutti i vincoli rispettati, almeno 16 parole, nessuna copia del prompt).

## Esperimenti completati

I punteggi indicano i prompt superati su IFEval strict. Le ore GPU si riferiscono all’addestramento e includono i pilot degli stadi v1, v3 e v4 e della replica.

| Esperimento | Esito | Ore GPU documentate |
|---|---|---:|
| Unnatural Instructions e varianti, 21 prove | Nessuna supera il Base | 6,2272 |
| Dolly, 4 prove | Nessuna supera il Base | 0,7922 |
| Modal, Dolly mix | 11,28% e 12,38% | — |
| Modal, v1 | 74/541 | 0,4259 |
| Modal, v3 e v4 | 105/541 e 125/541 | 0,2878 e 0,1905 |
| RTX 3090, valutazione completa | 101/541 e 124/541, test Formats su 392 esempi | 0,6620 |
| Modal, replica con seed 2027 | 130/541 | 0,1811 |
