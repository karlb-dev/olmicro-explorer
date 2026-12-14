"""Algebra tests run with NumPy; hook integration tests require real Torch.

Run: python -m unittest discover -s interventions -p 'test_*.py' -v
No weights, network, PEFT or GPU are needed for the tiny Torch tests. The tiny
class implements the ordinary LoRA forward contract, so an actual PEFT/model
whole-donor parity run is still required by run_abstention_surgery.py.
"""

import unittest

import numpy as np

from olmicro_explorer.labs.restoration.adapter_surgery import (
    Snapshot,
    capture,
    interpolate,
)
from olmicro_explorer.labs.restoration.factor_math import (
    effective_norms,
    factor_mixture,
)

try:
    import torch
except ImportError:
    torch = None


class AlgebraTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(705)
        self.a, self.b = rng.normal(size=(2, 5)), rng.normal(size=(4, 2))
        self.c, self.d = rng.normal(size=(3, 5)), rng.normal(size=(4, 3))

    def test_endpoints_and_dose_against_dense_update(self):
        for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
            a, b = factor_mixture(self.a, self.b, 2.0, self.c, self.d, 0.5, alpha)
            expected = (1 - alpha) * 2 * (self.b @ self.a) + alpha * 0.5 * (
                self.d @ self.c
            )
            np.testing.assert_allclose(b @ a, expected, rtol=1e-12, atol=1e-12)

    def test_norms_against_dense_matrices(self):
        actual = effective_norms(self.a, self.b, 2, self.c, self.d, 0.5)
        self.assertAlmostEqual(
            actual["recipient_update_frobenius"], np.linalg.norm(2 * self.b @ self.a)
        )
        self.assertAlmostEqual(
            actual["donor_update_frobenius"], np.linalg.norm(0.5 * self.d @ self.c)
        )
        self.assertAlmostEqual(
            actual["difference_frobenius"],
            np.linalg.norm(2 * self.b @ self.a - 0.5 * self.d @ self.c),
        )

    def test_gauge_change_is_not_a_model_change(self):
        r = np.array([[2.0, 0.25], [0.0, 0.5]])
        aa, bb = r @ self.a, self.b @ np.linalg.inv(r)
        norms = effective_norms(self.a, self.b, 2, aa, bb, 2)
        self.assertLess(norms["difference_frobenius"], 1e-6)
        self.assertGreater(np.linalg.norm(aa - self.a), 1.0)

    def test_factor_interpolation_has_unwanted_cross_terms(self):
        c, d = self.c[:2], self.d[:, :2]
        expected = 0.5 * (self.b @ self.a + d @ c)
        naive = (0.5 * self.b + 0.5 * d) @ (0.5 * self.a + 0.5 * c)
        self.assertGreater(np.linalg.norm(expected - naive), 0.1)
        a, b = factor_mixture(self.a, self.b, 1, c, d, 1, 0.5)
        np.testing.assert_allclose(b @ a, expected)

    def test_nonfinite_or_wrong_shapes_rejected(self):
        for alpha in [-1, 2, float("nan")]:
            with self.assertRaises(ValueError):
                factor_mixture(self.a, self.b, 1, self.c, self.d, 1, alpha)
        with self.assertRaises(ValueError):
            effective_norms(self.a, self.b, 1, self.c[:, :-1], self.d, 1)


if torch is not None:

    class TinyLoRA(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base_layer = torch.nn.Linear(4, 4).double().requires_grad_(False)
            self.lora_A = torch.nn.ModuleDict(
                {"default": torch.nn.Linear(4, 2, bias=False).double()}
            )
            self.lora_B = torch.nn.ModuleDict(
                {"default": torch.nn.Linear(2, 4, bias=False).double()}
            )
            self.lora_dropout = torch.nn.ModuleDict({"default": torch.nn.Identity()})
            self.scaling = {"default": 2.0}
            self.active_adapters = ["default"]
            self.use_dora = {"default": False}
            self.disable_adapters = False
            self.merged = False
            self.fan_in_fan_out = False

        def get_base_layer(self):
            return self.base_layer

        def forward(self, x):
            return (
                self.base_layer(x)
                + self.lora_B["default"](self.lora_A["default"](x))
                * self.scaling["default"]
            )

    class TinyBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj, self.v_proj = TinyLoRA(), TinyLoRA()

        def forward(self, x):
            return self.q_proj(x) + self.v_proj(x)

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([TinyBlock(), TinyBlock()])

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x


@unittest.skipIf(
    torch is None, "Torch unavailable: live forward-hook integration not tested"
)
class HookTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(705)
        self.model = TinyModel().eval()
        self.x = torch.randn(2, 3, 4, dtype=torch.float64)
        self.donor = capture(self.model, label="sft")
        with torch.no_grad():
            self.donor_output = self.model(self.x)
            for module in self.model.modules():
                if isinstance(module, TinyLoRA):
                    module.lora_A["default"].weight.add_(0.3)
                    module.lora_B["default"].weight.sub_(0.2)
            self.original = self.model(self.x)

    def test_no_op_and_full_donor(self):
        with torch.no_grad():
            with interpolate(self.model, self.donor, alpha=0):
                torch.testing.assert_close(
                    self.model(self.x), self.original, rtol=0, atol=0
                )
            with interpolate(self.model, self.donor, alpha=1):
                torch.testing.assert_close(
                    self.model(self.x), self.donor_output, rtol=1e-12, atol=1e-12
                )
            torch.testing.assert_close(
                self.model(self.x), self.original, rtol=0, atol=0
            )

    def test_selected_q_only_and_intermediate_dose(self):
        recipient = capture(self.model)
        with torch.no_grad():
            for alpha in [0.25, 0.5, 1.0]:
                x = self.x
                for i, layer in enumerate(self.model.layers):
                    values = []
                    for projection in ("q_proj", "v_proj"):
                        module = getattr(layer, projection)
                        key = f"layers.{i}.{projection}"
                        own, donor = recipient.modules[key], self.donor.modules[key]
                        w = own.scale * (own.b @ own.a)
                        if i == 0 and projection == "q_proj":
                            w = (1 - alpha) * w + alpha * donor.scale * (
                                donor.b @ donor.a
                            )
                        values.append(
                            torch.nn.functional.linear(
                                x, module.base_layer.weight + w, module.base_layer.bias
                            )
                        )
                    x = sum(values)
                with interpolate(
                    self.model,
                    self.donor,
                    blocks=[1],
                    projections=["q_proj"],
                    alpha=alpha,
                ):
                    torch.testing.assert_close(
                        self.model(self.x), x, rtol=1e-12, atol=1e-12
                    )

    def test_reverse_restoration_and_active_names(self):
        recipient = capture(self.model, label="dpo_ai")
        with torch.no_grad():
            for key, item in self.donor.modules.items():
                module = dict(self.model.named_modules())[key]
                module.lora_A["default"].weight.copy_(item.a)
                module.lora_B["default"].weight.copy_(item.b)
            torch.testing.assert_close(
                self.model(self.x), self.donor_output, rtol=0, atol=0
            )
            with interpolate(self.model, recipient, alpha=1) as manifest:
                self.assertTrue(
                    all(
                        row["recipient_adapter"] == row["donor_adapter"] == "default"
                        for row in manifest["modules"]
                    )
                )
                torch.testing.assert_close(
                    self.model(self.x), self.original, rtol=1e-12, atol=1e-12
                )
            torch.testing.assert_close(
                self.model(self.x), self.donor_output, rtol=0, atol=0
            )

    def test_exception_removes_hooks_and_preserves_weights(self):
        with torch.no_grad():
            with (
                self.assertRaisesRegex(RuntimeError, "deliberate"),
                interpolate(self.model, self.donor),
            ):
                self.model(self.x)
                raise RuntimeError("deliberate")
            torch.testing.assert_close(
                self.model(self.x), self.original, rtol=0, atol=0
            )
        self.assertTrue(
            all(
                not m._forward_hooks and not m._forward_pre_hooks
                for m in self.model.modules()
            )
        )

    def test_bad_snapshot_after_partial_install_removes_hooks(self):
        entries = dict(self.donor.modules)
        entries.pop(list(entries)[-1])
        broken = Snapshot(self.donor.model_identity, "broken", entries)
        with (
            torch.no_grad(),
            self.assertRaises(ValueError),
            interpolate(self.model, broken),
        ):
            pass
        self.assertTrue(
            all(
                not m._forward_hooks and not m._forward_pre_hooks
                for m in self.model.modules()
            )
        )

    def test_model_switch_and_training_are_rejected(self):
        with self.assertRaises(ValueError), interpolate(self.model, self.donor):
            pass  # gradients are enabled outside no_grad
        with (
            torch.no_grad(),
            self.assertRaises(ValueError),
            interpolate(TinyModel().eval(), self.donor),
        ):
            pass

    def test_factor_mutation_during_context_is_detected(self):
        with (
            torch.no_grad(),
            self.assertRaises(RuntimeError),
            interpolate(self.model, self.donor),
        ):
            self.model.layers[0].q_proj.lora_A["default"].weight.add_(0.1)
            self.model(self.x)

    def test_dora_and_missing_blocks_rejected(self):
        with (
            torch.no_grad(),
            self.assertRaises(ValueError),
            interpolate(self.model, self.donor, blocks=[100]),
        ):
            pass
        self.model.layers[0].q_proj.use_dora["default"] = True
        with self.assertRaises(ValueError):
            capture(self.model)


if __name__ == "__main__":
    unittest.main()
