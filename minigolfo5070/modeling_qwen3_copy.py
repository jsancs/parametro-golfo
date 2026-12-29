"""Qwen3 with a single pointer-generator head over the current document."""

import torch
import torch.nn.functional as F
from torch import nn
from transformers import Qwen3ForCausalLM
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.utils.generic import can_return_tuple


class Qwen3CopyForCausalLM(Qwen3ForCausalLM):
    def __init__(self, config):
        super().__init__(config)
        self.copy_query = nn.Linear(config.hidden_size, config.copy_head_dim, bias=False)
        self.copy_key = nn.Linear(config.hidden_size, config.copy_head_dim, bias=False)
        self.copy_gate = nn.Linear(config.hidden_size, 1)
        nn.init.normal_(self.copy_query.weight, std=config.initializer_range)
        nn.init.normal_(self.copy_key.weight, std=config.initializer_range)
        nn.init.zeros_(self.copy_gate.weight)
        nn.init.constant_(self.copy_gate.bias, -3.0)
        if getattr(config, "suffix_copy", False):
            self.suffix_score = nn.Parameter(torch.tensor([2.5, 2.5, 2.0, 1.0]))
            self.suffix_gate = nn.Parameter(torch.tensor([0.3, 1.2, 1.0, 0.7]))
        if getattr(config, "pair_dim", 0):
            self.pairs = nn.ModuleList(nn.Embedding(n, config.pair_dim) for n in config.pair_sizes)
            for table in self.pairs:
                nn.init.normal_(table.weight, std=config.initializer_range)
            self.pair_proj = nn.Linear(2 * config.pair_dim, config.hidden_size, bias=False)
            self.pair_gate = nn.Parameter(torch.zeros(config.hidden_size))

    def lexical_input(self, ids, attention_mask):
        x = self.model.embed_tokens(ids)
        valid = ids.ne(self.config.eos_token_id)
        if attention_mask is not None:
            valid &= attention_mask.bool()
        pair_valid = F.pad(valid[:, :-1] & valid[:, 1:], (1, 0))
        # A radix larger than the vocabulary and two coprime table sizes.
        # DirectML rounds some int32 products above 2**24. Only compute its indices on CPU.
        index_ids = ids.cpu() if ids.device.type == "privateuseone" else ids
        pair = F.pad(index_ids[:, :-1].int(), (1, 0)) * 37313 + index_ids.int()
        memory = torch.cat([table((pair % table.num_embeddings).to(ids.device, torch.long))
                            for table in self.pairs], -1)
        delta = self.pair_proj(memory) * self.pair_gate.sigmoid()
        return x + delta.masked_fill(~pair_valid.unsqueeze(-1), 0.0)

    def suffix_matches(self, ids, attention_mask):
        """At (t,j), match the suffix ending at t with the one ending at j-1."""
        visible = ids.ne(self.config.eos_token_id)
        if attention_mask is not None:
            visible &= attention_mask.bool()
        tokens = ids.masked_fill(~visible, -1)
        previous = F.pad(tokens, (1, 0), value=-1)[:, :-1]
        same = (tokens[:, :, None] == previous[:, None, :]) & visible[:, :, None]
        match = same
        yield match
        for _ in range(3):
            match = same & F.pad(match[:, :-1, :-1], (1, 0, 1, 0))
            yield match

    @can_return_tuple
    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
        inputs_embeds=None, labels=None, use_cache=None, cache_position=None, logits_to_keep=0,
        shift_labels=None, loss_only=False, num_items_in_batch=None, **kwargs,
    ):
        if input_ids is None or inputs_embeds is not None:
            raise ValueError("The copy head requires input_ids.")
        if use_cache or past_key_values is not None:
            raise ValueError("The copy head requires the full input prefix (use_cache=False).")
        if attention_mask is not None and attention_mask.ndim != 2:
            raise ValueError("The copy head expects a two-dimensional attention mask.")
        if getattr(self.config, "pair_dim", 0):
            inputs_embeds = self.lexical_input(input_ids, attention_mask)
        output = self.model(input_ids=input_ids if inputs_embeds is None else None,
                            inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                            position_ids=position_ids, cache_position=cache_position,
                            use_cache=False, **kwargs)
        hidden = output.last_hidden_state
        indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        queries = hidden[:, indices, :]
        vocab = self.lm_head(queries).float()

        positions = torch.arange(input_ids.size(1), device=input_ids.device)
        eos = input_ids.eq(self.config.eos_token_id)
        document = eos.int().cumsum(dim=1)
        valid = document[:, indices, None] == document[:, None, :]
        valid &= positions[indices, None] >= positions[None, :]
        valid &= ~eos[:, None, :]
        if attention_mask is not None:
            valid &= attention_mask[:, None, :].bool()
        keys = self.copy_key(hidden)
        scores = (self.copy_query(queries) @ keys.transpose(1, 2)).float()
        scores = scores * (self.config.copy_head_dim ** -0.5)
        gate = self.copy_gate(queries).float().squeeze(-1)
        if getattr(self.config, "suffix_copy", False):
            for i, match in enumerate(self.suffix_matches(input_ids, attention_mask)):
                hit = match[:, indices, :] & valid
                scores = scores + self.suffix_score[i] * hit.float()
                gate = gate + self.suffix_gate[i] * hit.any(dim=-1).float()
        scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
        weights = scores.softmax(dim=-1).masked_fill(~valid, 0.0)
        has_history = valid.any(dim=-1)
        log_vocab_weight = F.logsigmoid(-gate).masked_fill(~has_history, 0.0)
        log_copy_weight = F.logsigmoid(gate).masked_fill(~has_history, -torch.inf)

        loss = None
        if labels is not None or shift_labels is not None:
            targets = shift_labels if shift_labels is not None else F.pad(labels[:, 1:], (0, 1), value=-100)
            targets = targets[:, indices].to(input_ids.device)
            vocab_log_prob = -F.cross_entropy(vocab.flatten(0, 1), targets.reshape(-1), reduction="none")
            vocab_log_prob = vocab_log_prob.reshape_as(targets)
            copied = input_ids[:, None, :] == targets[:, :, None]
            copy_prob = weights.masked_fill(~copied, 0.0).sum(dim=-1)
            nll = -self.mix(vocab_log_prob, copy_prob, log_vocab_weight, log_copy_weight)
            keep = targets != -100
            count = keep.sum().clamp_min(1) if num_items_in_batch is None else num_items_in_batch
            loss = nll.masked_fill(~keep, 0.0).sum() / count

        logits = None
        if not loss_only:
            token_ids = input_ids[:, None, :].expand_as(weights)
            copy_prob = torch.zeros_like(vocab).scatter_add_(2, token_ids, weights)
            logits = self.mix(vocab.log_softmax(dim=-1), copy_prob,
                              log_vocab_weight.unsqueeze(-1), log_copy_weight.unsqueeze(-1))
        return CausalLMOutputWithPast(loss=loss, logits=logits, hidden_states=output.hidden_states,
                                      attentions=output.attentions)

    @staticmethod
    def mix(vocab_log_prob, copy_prob, log_vocab_weight, log_copy_weight):
        copy_log_prob = copy_prob.clamp_min(torch.finfo(copy_prob.dtype).tiny).log()
        copy_log_prob = copy_log_prob.masked_fill(copy_prob == 0, -torch.inf)
        return torch.logaddexp(vocab_log_prob + log_vocab_weight, copy_log_prob + log_copy_weight)

Qwen3CopyForCausalLM.register_for_auto_class("AutoModelForCausalLM")
