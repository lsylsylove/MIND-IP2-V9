"""Numerical invariants for attention and updates; no downloaded models needed."""
import json
from pathlib import Path
import tempfile
import unittest

import torch
from src.model_layers import AdditiveAttention, ScaledDotProductAttention
from src.numerics import checked_optimizer_step, save_failure


class NumericsTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(7)

    def test_softmax_matches_finite_formula_and_empty_rows_have_zero_gradients(self):
        layer = AdditiveAttention(4, 3)
        value = torch.randn(3, 5, 4, requires_grad=True)
        mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 0, 0], [0, 0, 0, 0, 0]])
        logits = layer.att_fc2(torch.tanh(layer.att_fc1(value)))
        exp = logits.exp() * mask.unsqueeze(-1)
        expected = (value * (exp / (exp.sum(1, keepdim=True) + 1e-8))).sum(1)
        actual = layer(value, mask)
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
        actual.square().sum().backward()
        self.assertTrue(torch.isfinite(value.grad).all())
        torch.testing.assert_close(value.grad[2], torch.zeros_like(value.grad[2]))

    def test_large_logits_are_finite_in_bf16_forward_and_backward(self):
        layer = AdditiveAttention(4, 3)
        with torch.no_grad():
            layer.att_fc2.bias.fill_(1000)
        value = torch.randn(2, 5, 4, requires_grad=True)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            logits = layer.att_fc2(torch.tanh(layer.att_fc1(value)))
            self.assertFalse(torch.isfinite(logits.exp()).all())
            actual = layer(value)
            self.assertTrue(torch.isfinite(actual).all())
            actual.square().sum().backward()
        for parameter in [value, *layer.parameters()]:
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_fully_masked_dot_attention_has_finite_backward(self):
        q, k, v = [torch.randn(2, 1, 3, 4, requires_grad=True) for _ in range(3)]
        mask = torch.ones(2, 1, 3, 3, dtype=torch.bool)
        mask[1] = False
        result, weights = ScaledDotProductAttention(4)(q, k, v, mask)
        torch.testing.assert_close(result[1], torch.zeros_like(result[1]))
        torch.testing.assert_close(weights[1], torch.zeros_like(weights[1]))
        result.square().sum().backward()
        for value in [q, k, v]:
            self.assertTrue(torch.isfinite(value.grad).all())
            torch.testing.assert_close(value.grad[1], torch.zeros_like(value.grad[1]))

    def test_gradient_guard_clips_and_refuses_invalid_update(self):
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scaler = torch.amp.GradScaler('cuda', enabled=False)
        model(torch.ones(1, 2)).sum().mul(100).backward()
        norm = checked_optimizer_step(model, optimizer, scaler, max_grad_norm=1)
        self.assertGreater(float(norm), 1)
        total = sum(parameter.grad.square().sum() for parameter in model.parameters()).sqrt()
        self.assertLessEqual(float(total), 1.00001)
        optimizer.zero_grad()
        for parameter in model.parameters():
            parameter.grad = torch.full_like(parameter, float('nan'))
        before = [parameter.detach().clone() for parameter in model.parameters()]
        with self.assertRaisesRegex(FloatingPointError, 'update refused'):
            checked_optimizer_step(model, optimizer, scaler)
        for expected, parameter in zip(before, model.parameters()):
            torch.testing.assert_close(expected, parameter)
        with tempfile.TemporaryDirectory() as root:
            report = save_failure(model, (torch.ones(2, 3), [2, 2]), root,
                                  'train', 4, 1576, torch.tensor(float('nan')))
            content = json.loads(report.read_text())
            self.assertEqual(len(content['nonfinite_gradients']), 2)
            self.assertEqual(content['nonfinite_parameters'], {})
            snapshot = torch.load(Path(content['batch_snapshot']), weights_only=True)
            torch.testing.assert_close(snapshot['batch'][0], torch.ones(2, 3))


if __name__ == '__main__':
    unittest.main()
