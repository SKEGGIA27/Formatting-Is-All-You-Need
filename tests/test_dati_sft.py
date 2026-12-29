import unittest
from unittest.mock import Mock

from miniple.codifica_dati import IGNORA, codifica_chat, token_padding


class TestDatiSFT(unittest.TestCase):
    def test_padding_usa_bos_solo_se_pad_manca(self):
        tokenizer = Mock()
        token = {"<|pad|>": 0, "<|bos|>": 1}
        tokenizer.token_to_id.side_effect = token.get
        self.assertEqual(token_padding(tokenizer), 0)
        del token["<|pad|>"]
        self.assertEqual(token_padding(tokenizer), 1)

    def test_lo_shift_supervisiona_solo_risposta_e_fine_risposta(self):
        tokenizer = Mock()
        tokenizer.token_to_id.side_effect = {"<|assistant_start|>": 5, "<|assistant_end|>": 6}.get
        tokenizer.encode.side_effect = [
            Mock(ids=[1, 2, 10, 11, 12, 5, 20, 21, 6]),
            Mock(ids=[20, 21, 6]),
        ]

        esempio = codifica_chat(
            "Istruzione", "", "Due token", tokenizer, 1, 9,
        )

        self.assertEqual(esempio.input_ids, [1, 2, 10, 11, 12, 5, 20, 21])
        self.assertEqual(esempio.labels, [IGNORA] * 5 + [20, 21, 6])
        self.assertEqual(esempio.risposta_ids, [20, 21, 6])
