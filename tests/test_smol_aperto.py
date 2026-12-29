import unittest

from data.scripts import prepara_smol_aperto


class TestVincoliAperti(unittest.TestCase):
    def test_separa_compito_e_vincoli_combinati(self):
        prompt = (
            "Your response should contain exactly 2 bullet points. Your answer must contain a "
            "title, wrapped in double angular brackets, such as <<Example>>. "
            "Explain two practical reasons to read books before sleeping."
        )
        compito, regole = prepara_smol_aperto.estrai(prompt)
        self.assertIn("practical reasons", compito)
        self.assertNotIn("Example", compito)
        self.assertEqual({regola["tipo"] for regola in regole}, {"lista", "titolo"})
        risposta = "<<Night reading>>\n\n- A quiet routine.\n- A new perspective."
        self.assertTrue(all(prepara_smol_aperto.verifica(r, risposta) for r in regole))
        self.assertFalse(
            all(prepara_smol_aperto.verifica(r, "- A quiet routine.") for r in regole)
        )

    def test_trova_risposte_copiate(self):
        richiesta = "Give three useful ideas for reading books on a train."
        self.assertTrue(prepara_smol_aperto.copia(richiesta, richiesta + " Three ideas."))
        self.assertFalse(
            prepara_smol_aperto.copia(richiesta, "Choose a short book or an audiobook.")
        )

    def test_frequenza_conta_parole_intere(self):
        regola = {
            "tipo": "frequenza",
            "unita": "word",
            "valore": "read",
            "relazione": "exactly",
            "n": 2,
        }
        self.assertTrue(prepara_smol_aperto.verifica(regola, "Read more and read widely."))
        self.assertFalse(prepara_smol_aperto.verifica(regola, "Reading and rereading."))
