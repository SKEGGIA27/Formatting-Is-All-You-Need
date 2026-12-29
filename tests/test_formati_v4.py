from random import Random
import unittest

from data.scripts import prepara_formati_v4, prepara_smol_aperto


class TestFormatiV4(unittest.TestCase):
    def test_le_trasformazioni_conservano_compito_e_gruppo(self):
        riga = {
            "id": "test",
            "compito": "Explain why healthy habits matter.",
            "gruppo": 3,
            "response": "A healthy daily routine makes time for movement, rest, and company. "
            "A walk in the morning helps you stay active and makes it easier "
            "to focus on your plans during the day.",
        }
        for formato in prepara_formati_v4.FAMIGLIE:
            with self.subTest(formato=formato):
                nuova = prepara_formati_v4.variante(riga, formato, Random(1337))
                self.assertIn(riga["compito"], nuova["instruction"])
                self.assertEqual(nuova["gruppo"], 3)
                self.assertTrue(
                    all(
                        prepara_smol_aperto.verifica(v, nuova["response"]) for v in nuova["regole"]
                    )
                )

    def test_json_richiede_una_chiave_e_una_risposta_testuale(self):
        r = {"tipo": "oggetto_json", "chiave": "notes"}
        self.assertTrue(prepara_smol_aperto.verifica(r, '{"notes": "A useful reply."}'))
        self.assertFalse(prepara_smol_aperto.verifica(r, '{"wrong": "A useful reply."}'))
        self.assertFalse(prepara_smol_aperto.verifica(r, '{"notes": 1}'))
        self.assertFalse(prepara_smol_aperto.verifica(r, '{"notes": "Text", "notes": "Again"}'))
