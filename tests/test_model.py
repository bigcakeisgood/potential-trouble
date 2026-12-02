import unittest

import torch

from model import ByteTokenizer, GPTConfig, GPTLanguageModel


class ModelTests(unittest.TestCase):
    def test_byte_tokenizer_round_trip(self):
        text = "Hello, κόσμε! 🌍"
        self.assertEqual(ByteTokenizer.decode(ByteTokenizer.encode(text)), text)

    def test_forward_shape_and_loss(self):
        config = GPTConfig(block_size=16, n_embd=32, n_head=4, n_layer=2)
        model = GPTLanguageModel(config)
        x = torch.randint(0, 256, (2, 12))
        logits, loss = model(x, x)
        self.assertEqual(tuple(logits.shape), (2, 12, 256))
        self.assertIsNotNone(loss)
        self.assertTrue(torch.isfinite(loss).item())

    def test_generation_length(self):
        config = GPTConfig(block_size=8, n_embd=16, n_head=2, n_layer=1, dropout=0)
        model = GPTLanguageModel(config)
        prompt = torch.tensor([[65, 66, 67]])
        result = model.generate(prompt, max_new_tokens=5)
        self.assertEqual(tuple(result.shape), (1, 8))


if __name__ == "__main__":
    unittest.main()
