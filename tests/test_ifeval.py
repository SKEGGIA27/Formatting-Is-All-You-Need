import unittest

from miniple.valutazione_ifeval import differenza_appaiata, punteggi


class TestIFEval(unittest.TestCase):
    def test_il_punteggio_per_prompt_richiede_tutti_i_vincoli(self):
        righe = [
            {"strict": [True, False], "loose": [True, True]},
            {"strict": [True], "loose": [True]},
        ]

        self.assertEqual(punteggi(righe), {
            "strict": {"prompt_level": 0.5, "instruction_level": 2 / 3},
            "loose": {"prompt_level": 1.0, "instruction_level": 1.0},
        })

    def test_bootstrap_confronta_gli_stessi_prompt_nello_stesso_ordine(self):
        a = [{"key": 1, "strict": [True]}, {"key": 2, "strict": [True]}]
        base = [{"key": 1, "strict": [False]}, {"key": 2, "strict": [False]}]

        self.assertEqual(differenza_appaiata(a, base), {
            "differenza_pp": 100.0, "ic95_pp": [100.0, 100.0],
        })
        with self.assertRaises(ValueError):
            differenza_appaiata(a, list(reversed(base)))
