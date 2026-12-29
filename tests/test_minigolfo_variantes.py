import unittest

import torch
import torch.nn.functional as F
from transformers import Qwen3Config

from minigolfo5070.modeling_qwen3_copy import Qwen3CopyForCausalLM
from minigolfo5070.optim import Muon


class TestCopyHead(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)
        config = Qwen3Config(vocab_size=32, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                             head_dim=8, copy_head_dim=8, eos_token_id=1, use_cache=False)
        self.model = Qwen3CopyForCausalLM(config)

    def test_loss_matches_full_distribution(self):
        tokens = torch.tensor([[1, 2, 2, 4, 1, 7]])
        targets = torch.tensor([[2, 2, 4, 1, 7, -100]])
        logits = self.model(tokens).logits
        torch.testing.assert_close(logits.logsumexp(dim=-1), torch.zeros_like(tokens, dtype=logits.dtype))
        expected = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        loss = self.model(tokens, shift_labels=targets, loss_only=True).loss
        torch.testing.assert_close(loss, expected)
        loss.backward()
        for layer in (self.model.copy_query, self.model.copy_key, self.model.copy_gate):
            self.assertTrue(layer.weight.grad.isfinite().all())
            self.assertGreater(layer.weight.grad.norm().item(), 0)

    @torch.no_grad()
    def test_suffix_and_document_reset(self):
        original = torch.tensor([[2, 4, 1, 7, 5]])
        changed = torch.tensor([[2, 4, 1, 8, 9]])
        logits = self.model(original).logits
        torch.testing.assert_close(logits[:, :3], self.model(changed).logits[:, :3])
        vocab = self.model.lm_head(self.model.model(original).last_hidden_state)
        torch.testing.assert_close(logits[:, 2], vocab[:, 2].log_softmax(dim=-1))
        torch.testing.assert_close(logits[:, -1:], self.model(original, logits_to_keep=1).logits)


class TestNorMuon(unittest.TestCase):
    def test_partitioned_and_tall_matrices_step(self):
        q = torch.nn.Parameter(torch.ones(8, 8))
        up = torch.nn.Parameter(torch.ones(16, 8))
        optimizer = Muon([("layer.q_proj.weight", q), ("layer.up_proj.weight", up)], normuon=True)
        for _ in range(2):
            for param in (q, up):
                param.grad = torch.randn_like(param)
            optimizer.step()
        for param in (q, up):
            self.assertTrue(param.isfinite().all())
            self.assertFalse(torch.equal(param, torch.ones_like(param)))
            self.assertEqual(optimizer.state[param]["variance"].shape, (1, 8, 1))
