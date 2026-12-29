"""Verifica i pilot e la provenienza dei checkpoint senza scaricare i pesi."""

import unittest

from miniple.preparazione_sft import leggi_json
from miniple.riferimenti_base import RADICE
from miniple.rtx3090 import STADI, verifica_protocollo

REPORT = RADICE / "reports/rtx3090"


class TestConsegna(unittest.TestCase):
    def test_pilot(self):
        verifica_protocollo()
        for stadio in STADI:
            prova = REPORT / stadio / "esecuzioni/prova"
            esito = leggi_json(prova / "sanity.json")
            self.assertTrue(esito["superato"])
            self.assertLess(esito["ce_pilot_ricaricato"], 0.65 * esito["ce_iniziale"])

    def test_pesi_e_stadi(self):
        righe = (RADICE / "models/SHA256SUMS").read_text().splitlines()
        pesi = {nome: sha for sha, nome in (r.split() for r in righe)}
        config = leggi_json(REPORT / "valutazioni/ifeval-01/run.json")["configurazione"]
        for nome in ("base", *STADI):
            file = "miniple-50b.pt" if nome == "base" else f"{nome}-epoca-2.pt"
            self.assertEqual(config["checkpoints"][nome]["sha256"], pesi[file])
            ritenzione = leggi_json(REPORT / f"valutazioni/ritenzione/{nome}.json")
            self.assertEqual(ritenzione["sha256_checkpoint"], pesi[file])
        for stadio in STADI:
            pilot = leggi_json(REPORT / stadio / "esecuzioni/prova/run.json")
            self.assertEqual(pilot["sha256_finale"], pesi[f"{stadio}-pilot.pt"])
            dev = leggi_json(REPORT / stadio / "valutazioni/dev/selezione.json")
            self.assertEqual(dev["sha256"], pesi[f"{stadio}-{dev['scelto']}.pt"])
        v4 = leggi_json(REPORT / "formati-v4/esecuzioni/finale/run.json")
        self.assertEqual(v4["configurazione"]["sha256_iniziale"], pesi["smol-v3-epoca-2.pt"])
        scheda = leggi_json(REPORT / "result.json")
        self.assertEqual(scheda["evaluation"]["checkpoint_sha256"], pesi["formati-v4-epoca-2.pt"])
        self.assertEqual(
            scheda["code_revision_or_patch"], leggi_json(REPORT / "versione.json")["commit"]
        )
