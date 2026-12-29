"""Verifica il passaggio da v3 a v4 e gli arresti prima delle valutazioni."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from miniple import rtx3090, stadi_sft


class TestRTX3090(unittest.TestCase):
    def test_scelta_epoca(self):
        report = {
            "epoca-1": {"passano": 62, "ce": 1.2},
            "epoca-2": {"passano": 62, "ce": 1.2},
        }
        self.assertEqual(stadi_sft.scegli_epoca(report), "epoca-1")
        report["epoca-2"]["ce"] = 1.1
        self.assertEqual(stadi_sft.scegli_epoca(report), "epoca-2")
        report["epoca-1"]["passano"] = 63
        self.assertEqual(stadi_sft.scegli_epoca(report), "epoca-1")

    def test_prima_epoca_e_ripresa(self):
        chiamate = []

        def simula(cartella, dati, file, sha, fase, versione):
            chiamate.append((cartella.name, fase, file, sha))
            if fase == "prova":
                return {"superato": True}
            # La prima epoca v3 può vincere anche se esiste un finale.pt.
            nome = "passo-0513.pt" if cartella.name == "smol-v3" else "finale.pt"
            pesi = cartella / nome
            pesi.write_bytes(nome.encode())
            scheda = {
                "scelto": "epoca-1" if nome.startswith("passo") else "epoca-2",
                "checkpoint": nome,
                "sha256": rtx3090.sha_file(pesi),
                "passo": 513 if nome.startswith("passo") else 526,
            }
            dev = cartella / "valutazioni/dev"
            dev.mkdir(parents=True, exist_ok=True)
            (dev / "selezione.json").write_text(json.dumps(scheda))

        with TemporaryDirectory() as tmp, patch.object(stadi_sft, "addestra", simula):
            radice = Path(tmp)
            (radice / "condivisi").mkdir()
            base = (radice / "condivisi/base.pt", rtx3090.SHA_BASE)
            for _ in range(2):
                pesi, passi = rtx3090.addestra_stadi(radice, base, {})
                self.assertEqual(passi, {"base": None, "smol-v3": 513, "formati-v4": 526})
                self.assertEqual(
                    chiamate[-4:],
                    [
                        ("smol-v3", "prova", *base),
                        ("smol-v3", "finale", *base),
                        ("formati-v4", "prova", *pesi["smol-v3"]),
                        ("formati-v4", "finale", *pesi["smol-v3"]),
                    ],
                )
            pesi["smol-v3"][0].write_bytes(b"alterato")
            with self.assertRaisesRegex(ValueError, "Impronta errata"):
                rtx3090.checkpoint_scelto(radice / "smol-v3")

    def test_pilot_fallito_blocca_training(self):
        with TemporaryDirectory() as tmp, patch.object(stadi_sft, "addestra") as addestra:
            addestra.return_value = {"superato": False}
            with self.assertRaisesRegex(RuntimeError, "Pilot fallito"):
                rtx3090.addestra_stadi(Path(tmp), (Path("base.pt"), rtx3090.SHA_BASE), {})
            self.assertEqual(addestra.call_count, 1)

    def test_dev_fallito_blocca_valutazione(self):
        with TemporaryDirectory() as tmp:
            cartella = Path(tmp)
            dev = cartella / "valutazioni/dev"
            dev.mkdir(parents=True)
            (dev / "selezione.json").write_text('{"scelto": null, "motivo": "Soglia dev"}')
            with self.assertRaisesRegex(RuntimeError, "Soglia dev"):
                rtx3090.checkpoint_scelto(cartella)

    def test_ripresa_oltre_cento_casi(self):
        from miniple import valutazione_ifeval as ifeval

        casi = [
            {"id": i, "instruction": str(i), "response": "attesa", "regole": []}
            for i in range(103)
        ]
        pesi = {"base": (Path("base.pt"), "sha")}
        with (
            TemporaryDirectory() as tmp,
            patch.object(ifeval, "carica_generatore"),
            patch.object(ifeval, "genera_risposta", return_value=("risposta", "fine")) as genera,
        ):
            cartella = Path(tmp)
            stadi_sft.generazioni(cartella, casi[:100], None, pesi)
            genera.reset_mock()
            report = stadi_sft.generazioni(cartella, casi, None, pesi)
            self.assertEqual(genera.call_count, 3)
            self.assertEqual(report["base"]["totale"], 103)
            modificato = {**casi[0], "instruction": "Testo diverso"}
            with self.assertRaisesRegex(ValueError, "Risposte incompatibili"):
                stadi_sft.generazioni(cartella, [modificato, *casi[1:]], None, pesi)
            with self.assertRaisesRegex(ValueError, "ID duplicati"):
                stadi_sft.generazioni(cartella, casi + casi[:1], None, pesi)
