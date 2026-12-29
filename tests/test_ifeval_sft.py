import os
from pathlib import Path
import sys
import unittest

from data.scripts import audit_ifeval, prepara_split

from miniple import valutazione_ifeval


class TestVincoliSFT(unittest.TestCase):
    def test_prefisso_uguale_alla_generazione_con_e_senza_contesto(self):
        for contesto in ("", "valore: 12"):
            with self.subTest(contesto=contesto):
                prompt = "Estrai il valore"
                if contesto:
                    prompt += "\n" + contesto
                chat = prepara_split.testo_chat("Estrai il valore", contesto, "12")
                self.assertEqual(
                    chat, valutazione_ifeval.TEMPLATE.format(prompt=prompt) + "12<|assistant_end|>"
                )

    def test_audit_rileva_un_prompt_inserito_nel_contesto(self):
        frase = "The quiet museum opened a new exhibition in the east hall last Sunday."
        sovrapposto = {"instruction": "Answer clearly.", "context": frase, "response": "Yes."}
        distinto = {
            "instruction": "Print the reservation number.",
            "context": "Number 37",
            "response": "37",
        }
        self.assertEqual(
            audit_ifeval.audit_ifeval([distinto, sovrapposto], [{"prompt": frase}]),
            ([distinto], 1),
        )

    @unittest.skipUnless(os.environ.get("MINIPLE_IFEVAL_SCORER"), "Scorer ufficiale non montato")
    def test_scorer_ufficiale_richiede_tutti_i_vincoli(self):
        sys.path.insert(0, str(Path(os.environ["MINIPLE_IFEVAL_SCORER"])))
        self.addCleanup(sys.path.pop, 0)
        from instruction_following_eval.evaluation_lib import InputExample

        esempio = InputExample(
            key=1,
            prompt="An answer in quotes with no commas.",
            instruction_id_list=["startend:quotation", "punctuation:no_comma"],
            kwargs=[{}, {}],
        )
        for risposta, atteso in (
            ('"text here"', [True, True]),
            ('"text, here"', [True, False]),
            ("text here", [False, True]),
        ):
            righe = valutazione_ifeval.valuta_risposte(
                [esempio],
                [
                    {"key": 1, "prompt": esempio.prompt, "response": risposta},
                ],
            )
            self.assertEqual(righe[0]["strict"], atteso)
