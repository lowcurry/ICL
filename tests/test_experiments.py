import unittest
from dataclasses import replace

import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
import torch
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from icl.config import Config, MODES
from icl.metrics import apply_temperature, fit_temperature, paired_difference
from icl.ppo import Policy, Transition, assign_advantages, update
from icl.records import Example
from icl.retrieval import RetrievalIndex
from icl.scoring import LabelScorer
from icl.selection import Search


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(5)
        vocabulary = ['<pad>', '<unk>', '<eos>', 'A', 'B', 'neutral', 'pos', 'itive',
                      'Definition', 'query', 'demo', 'red', 'blue', ':', '.']
        tok = Tokenizer(WordLevel(vocab={text: i for i, text in enumerate(vocabulary)}, unk_token='<unk>'))
        tok.pre_tokenizer = Whitespace()
        cls.tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token='<pad>', eos_token='<eos>')
        cls.model = LlamaForCausalLM(LlamaConfig(
            vocab_size=len(vocabulary), hidden_size=24, intermediate_size=48, num_hidden_layers=3,
            num_attention_heads=3, num_key_value_heads=3, max_position_embeddings=128,
            pad_token_id=0, bos_token_id=2, eos_token_id=2,
        )).eval()
        cls.cfg = Config(k=2, max_candidates=3, beam_size=2, branch_factor=2, rerank_candidates=2,
                         scoring_batch_size=3, max_input_length=64, scoring_token_budget=128,
                         hidden_dim=16, device='cpu', lens_layers=3, quiet=True)
        cls.source = [
            Example('s1', 'demo red', 'Definition: demo red', 'A', 'source', 'red'),
            Example('s2', 'demo blue', 'Definition: demo blue', 'B', 'source', 'blue'),
            Example('s3', 'demo blue red', 'Definition: demo blue red', 'A', 'source', 'blue red'),
        ]
        cls.target = Example('test1', 'query red', 'Definition: query red', 'A', 'target', 'query red')

    def test_multitoken_matches_teacher_forced_manual_likelihood(self):
        scorer = LabelScorer(self.model, self.tokenizer, ('pos itive', 'neutral'), self.cfg)
        prompts = ['Definition: query', 'Definition: query red blue']
        scores = scorer.score(prompts)
        for prompt, result in zip(prompts, scores):
            ids = list(scorer.encoded(prompt))
            manual = []
            with torch.inference_mode():
                for label in scorer.label_ids:
                    logits = self.model(torch.tensor([ids + list(label[:-1])])).logits[0]
                    chosen = logits.log_softmax(-1)[len(ids)-1:, :].gather(1, torch.tensor(label)[:, None])
                    manual.append(chosen.mean())
            expected = torch.stack(manual).softmax(0).numpy()
            np.testing.assert_allclose(result.probabilities, expected, atol=1e-6)
        calls = scorer.forward_calls
        self.assertEqual(scorer.score(prompts), scores)
        self.assertEqual(scorer.forward_calls, calls)

    def test_single_token_and_lens_batch_match_unpadded(self):
        prompts = ['Definition: query', 'Definition: query red blue']
        for layers in (1, 3):
            batched = LabelScorer(self.model, self.tokenizer, ('A', 'B'), self.cfg, layers).score(prompts)
            singles = [
                LabelScorer(self.model, self.tokenizer, ('A', 'B'), self.cfg, layers).score([prompt])[0]
                for prompt in prompts
            ]
            np.testing.assert_allclose([p.probabilities for p in singles], [p.probabilities for p in batched], atol=1e-6)

    def test_search_modes_keep_unique_shots_and_matched_budget(self):
        index = RetrievalIndex(self.source, 'tfidf')
        counts = {}
        for mode in MODES:
            cfg = replace(self.cfg, selection_mode=mode)
            eval_scorer = LabelScorer(self.model, self.tokenizer, ('A', 'B'), cfg)
            reward = LabelScorer(self.model, self.tokenizer, ('A', 'B'), cfg, layer_count=3)
            policy = Policy(2, cfg.hidden_dim, 0.0).eval()
            search = Search(cfg, index, replace(self.target, label=None), reward, eval_scorer)
            chosen, result = search.select(policy)
            self.assertIn(result.label, {'A', 'B'})
            self.assertEqual(len(set(chosen)), cfg.effective_k)
            self.assertEqual(eval_scorer.scored_prompts, search.eval_count)
            counts[mode] = (search.reward_count, search.eval_count)
        self.assertEqual(counts['rl'], counts['reward_beam'])
        self.assertEqual(counts['rl'][1], self.cfg.rerank_candidates)
        self.assertEqual(counts['tfidf_topk'], (0, 1))

    def test_retrievers_and_label_free_ranking(self):
        class Encoder:
            def encode(self, values):
                return np.array([[float('red' in text), float('blue' in text)] for text in values])
        for method in ('tfidf', 'bm25', 'graph', 'dense', 'hybrid', 'hybrid_mmr'):
            encoder = Encoder() if method in ('dense', 'hybrid', 'hybrid_mmr') else None
            index = RetrievalIndex(self.source, method, encoder)
            candidates, _ = index.rank(replace(self.target, label=None), 2, excluded=frozenset({'blue'}))
            self.assertEqual(set(candidates), {0, 2})

    def test_ppo_old_new_ratio_starts_at_one_with_critic_dropout(self):
        cfg = replace(self.cfg, dropout=0.7)
        agent = Policy(2, cfg.hidden_dim, cfg.dropout).eval()
        items = []
        for count in (2, 3):
            state = torch.randn(8)
            features = torch.randn(count, 12)
            with torch.no_grad():
                logits, value = agent(state, features)
                action = torch.tensor(0)
                log_prob = logits.log_softmax(0)[0]
            items.append(Transition(state, features, action, log_prob, value.item(), 1.0))
        assign_advantages(items, 0.99, 0.95, 'gae')
        report = update(agent, torch.optim.Adam(agent.parameters()), items, cfg)
        self.assertLess(report['first_ratio_error'], 1e-5)

    def test_temperature_preserves_prediction_and_uses_held_out_labels(self):
        rows = [
            {"true_label": "A", "pred": "A", "probabilities": {"A": 0.99, "B": 0.01}},
            {"true_label": "B", "pred": "A", "probabilities": {"A": 0.99, "B": 0.01}},
        ]
        temperature = fit_temperature(rows, ("A", "B"))
        self.assertGreater(temperature, 1)
        output = apply_temperature(rows, ("A", "B"), temperature)
        self.assertEqual(output[0]["pred"], "A")
        self.assertLess(output[0]["max_prob"], 0.99)
        self.assertAlmostEqual(sum(output[0]["probabilities"].values()), 1)

    def test_paired_metrics_require_identical_ids(self):
        a = {'id': 'a', 'true_label': 'A', 'correct': True}
        b = dict(a, correct=False)
        results = paired_difference({42: [a]}, {42: [b]}, replicates=20)
        self.assertEqual(results['reference_minus_comparison_pp'], 100.0)
        with self.assertRaises(ValueError):
            paired_difference({42: [a]}, {42: [dict(b, id='b')]})


if __name__ == '__main__':
    unittest.main()
