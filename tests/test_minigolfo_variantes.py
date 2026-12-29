import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, Qwen3Config

from minigolfo5070 import train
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
        tokens = torch.tensor([[1, 2, 4, 2, 1, 7]])
        targets = torch.tensor([[2, 4, 2, 1, 7, -100]])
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
        if hasattr(self.model, "pairs"):
            inputs = self.model.lexical_input(original, None)
            hidden = self.model.model(inputs_embeds=inputs).last_hidden_state
        else:
            hidden = self.model.model(original).last_hidden_state
        vocab = self.model.lm_head(hidden)
        torch.testing.assert_close(logits[:, 2], vocab[:, 2].log_softmax(dim=-1))
        torch.testing.assert_close(logits[:, -1:], self.model(original, logits_to_keep=1).logits)


class TestEco(TestCopyHead):
    def setUp(self):
        super().setUp()
        config = self.model.config
        config.tie_word_embeddings = True
        config.suffix_copy = True
        config.pair_dim = 4
        config.pair_sizes = [53, 59]
        self.model = Qwen3CopyForCausalLM(config)

    def test_exact_suffix(self):
        ids = torch.tensor([[2, 3, 4, 5, 6, 2, 3, 4, 5, 1, 5]])
        for size, match in enumerate(self.model.suffix_matches(ids, None), 1):
            self.assertTrue(match[0, 8, 4])
            self.assertFalse(match[0, 8, 5])
            self.assertEqual(match[0, 10, 4].item(), size == 1)
            self.assertFalse(match[0, :, 0].any())
            self.assertFalse(match[0, 9].any())
        mask = torch.ones_like(ids)
        mask[:, 2] = 0
        matches = list(self.model.suffix_matches(ids, mask))
        self.assertTrue(matches[0][0, 8, 4])
        self.assertFalse(matches[1][0, 8, 4])

    def test_pair_reset(self):
        ids = torch.tensor([[2, 3, 4, 1, 5, 6]])
        mask = torch.tensor([[1, 0, 1, 1, 1, 1]])
        original = self.model.model.embed_tokens(ids)
        augmented = self.model.lexical_input(ids, mask)
        torch.testing.assert_close(original[:, :5], augmented[:, :5])
        self.assertFalse(torch.equal(original[:, 5], augmented[:, 5]))

    @torch.no_grad()
    def test_gate_sees_only_valid_matches(self):
        # At t=4 the suffix [2] occurs before EOS, in padding, and in the future.
        ids = torch.tensor([[2, 7, 1, 2, 2, 3, 2, 5]])
        mask = torch.tensor([[1, 1, 1, 0, 1, 1, 1, 1]])
        enhanced = self.model(ids, attention_mask=mask).logits
        self.model.config.suffix_copy = False
        without = self.model(ids, attention_mask=mask).logits
        torch.testing.assert_close(enhanced[:, 4], without[:, 4])
        self.assertFalse(torch.equal(enhanced[:, 6], without[:, 6]))

    def test_gradients_and_hf(self):
        ids = torch.tensor([[1, 2, 3, 4, 5, 6, 2, 3, 4, 5, 6, 1]])
        out = self.model(ids, labels=ids)
        expected = F.cross_entropy(out.logits[:, :-1].flatten(0, 1), ids[:, 1:].flatten())
        torch.testing.assert_close(out.loss, expected)
        out.loss.backward()
        for parameter in (self.model.suffix_score, self.model.suffix_gate, self.model.pair_gate,
                          self.model.pair_proj.weight, *self.model.pairs.parameters()):
            self.assertTrue(parameter.grad.isfinite().all())
            self.assertGreater(parameter.grad.norm().item(), 0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ck_100"
            self.model.save_pretrained(path, safe_serialization=True)
            loaded = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, trust_remote_code=True)
            self.assertIs(loaded.lm_head.weight, loaded.model.embed_tokens.weight)
            torch.testing.assert_close(loaded(ids).logits, out.logits)

    @torch.no_grad()
    def test_every_prefix_matches(self):
        ids = torch.tensor([[2, 4, 2, 4, 2, 4, 3, 5, 1, 2, 4, 2, 4, 2]])
        full = self.model(ids).logits
        for size in range(1, ids.size(1)):
            last = self.model(ids[:, :size], logits_to_keep=1).logits
            torch.testing.assert_close(last, full[:, size - 1:size])

    @torch.no_grad()
    def test_ema_does_not_replace_live_parameters(self):
        ema = {}
        self.model.suffix_gate.fill_(1)
        train.update_ema(self.model, ema, 1, 0.1)
        self.model.suffix_gate.fill_(3)
        train.update_ema(self.model, ema, 2, 0.1)
        exported = train.export_state(self.model, ema)
        self.assertIs(exported["lm_head.weight"], exported["model.embed_tokens.weight"])
        self.assertTrue((exported["suffix_gate"] == 2).all())
        self.assertTrue((self.model.suffix_gate == 3).all())


class TestEcoBudget(unittest.TestCase):
    def test_final(self):
        args = SimpleNamespace(perfil="final", variante="eco", receta="eco", ema=False,
                               lote=train.ECO_BATCH, total=20_000)
        with torch.device("meta"):
            model = train.make_model(args.perfil, args.variante, pairs=True)
            opts = train.make_optimizers(model, args, False)
            cost = train.budget(model, args, opts)
        self.assertEqual(cost["tokens"], 500_000_000)
        self.assertEqual(cost["parametros"], 73_807_369)
        self.assertEqual(cost["parametros_activos"], 69_614_153)
        self.assertEqual(cost["flops_atencion_cuadrada"], 57_600_000_000_000_000)
        # Q, O, K, V, three MLP matrices per layer, pointer Q/K/gate and pair projection.
        def ns(a, b):
            return 10 * a**2 * (2 * b + a)

        per_layer = 2 * ns(640, 640) + 2 * ns(128, 640) + 3 * ns(640, 1536)
        self.assertEqual(cost["flops_muon"], 20_000 * (15 * per_layer + 3 * ns(64, 640) + ns(1, 640)))
        self.assertEqual(cost["flops"], 297_814_198_801_800_000)
        self.assertEqual(sum(v for k, v in cost.items() if k.startswith("flops_")), cost["flops"])
        args.ema = True
        self.assertEqual(train.budget(model, args, opts)["flops"], 297_820_103_391_320_000)
        self.assertEqual(list(train.checkpoint_cuts(args.total)), [2000, 5000, 10000, 15000, 20000])
        args.total = 21_000
        with self.assertRaisesRegex(ValueError, "excedido"):
            train.budget(model, args, opts)

    def test_interrupted_training(self):
        mini = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                    num_attention_heads=4, num_key_value_heads=2, head_dim=8)
        rows = np.random.default_rng(42).integers(1, 16, size=(36, 17), dtype=np.uint16)

        def run(path, *extra):
            argv = ["train.py", "--perfil", "qwen-local", "--variante", "eco", "--pares", "--ema", "--pasos", "8",
                    "--microbatch", "3", "--datos", "synthetic", "--hilos", "1",
                    "--dispositivo", "cpu", "--salida", str(path), *extra]
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                train.main()

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        with (tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]),
              patch.multiple(train, SMALL=mini, CTX=16, HOLDOUT_START=32, HOLDOUT_ROWS=4),
              patch.object(train, "load_rows", return_value=rows)):
            direct, resumed = Path(tmp) / "direct", Path(tmp) / "resumed"
            run(direct)
            run(resumed, "--hasta", "3")
            run(resumed)
            state = torch.load(resumed / "resume.pt", weights_only=True)
            expected = torch.load(direct / "resume.pt", weights_only=True)
            for key in ("model", "optimizers", "ema"):
                torch.testing.assert_close(state[key], expected[key], rtol=0, atol=0)
            for name in train.checkpoint_cuts(8).values():
                self.assertTrue((resumed / name / "model.safetensors").is_file())
            loaded = AutoModelForCausalLM.from_pretrained(
                resumed / "ck_100", local_files_only=True, trust_remote_code=True
            )
            for name, parameter in loaded.named_parameters():
                torch.testing.assert_close(parameter, state["ema"][name], rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, "incompatible"):
                run(resumed, "--semilla", "102")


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
