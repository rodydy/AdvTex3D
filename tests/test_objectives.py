import unittest

import torch

from adv3d import DetectorLossAdapter, DetectorObjective, LossOutput, LossTerm, StepContext, aggregate_losses


class DummyDetector(DetectorLossAdapter):
    def __init__(self) -> None:
        self.training = False
        self.weight = torch.nn.Parameter(torch.tensor(2.0))

    def train(self) -> None:
        self.training = True

    def compute_loss(self, images, targets) -> LossOutput:
        total = images.mean() * self.weight
        return LossOutput(total, {"mean": total})


class ObjectiveTest(unittest.TestCase):
    def test_weighted_terms_are_aggregated_with_names_and_gradients(self) -> None:
        texture = torch.tensor([1.0, 2.0], requires_grad=True)
        context = StepContext(texture=texture)
        terms = [
            LossTerm("sum", lambda current: current.texture.sum(), weight=2.0),
            LossTerm(
                "square",
                lambda current: LossOutput(
                    current.texture.square().mean(),
                    {"raw": current.texture.square().mean()},
                ),
                weight=0.5,
            ),
        ]

        output = aggregate_losses(terms, context)

        expected = 2 * texture.sum() + 0.5 * texture.square().mean()
        self.assertTrue(torch.allclose(output.total, expected))
        self.assertEqual(set(output.components), {"sum", "square", "square/raw"})
        self.assertTrue(torch.allclose(context.losses["sum"], 2 * texture.sum()))
        output.total.backward()
        self.assertTrue(torch.allclose(texture.grad, 2 + 0.5 * texture.detach()))

    def test_detector_objective_retains_output(self) -> None:
        detector = DummyDetector()
        images = torch.tensor([[[[0.25]]]], requires_grad=True)
        batch = type("Batch", (), {"images": images, "targets": ()})()
        context = StepContext(composite=batch)
        term = LossTerm("detector", DetectorObjective(detector))

        output = aggregate_losses([term], context)
        output.total.backward()

        self.assertIsInstance(context.detector_output, LossOutput)
        self.assertEqual(float(output.total), 0.5)
        self.assertEqual(float(images.grad), 2.0)

    def test_duplicate_names_and_non_scalar_losses_are_rejected(self) -> None:
        context = StepContext(texture=torch.ones(2))
        duplicate = [LossTerm("same", lambda current: current.texture.sum())] * 2
        with self.assertRaisesRegex(ValueError, "unique"):
            aggregate_losses(duplicate, context)
        with self.assertRaisesRegex(ValueError, "scalar"):
            aggregate_losses([LossTerm("vector", lambda current: current.texture)], context)


if __name__ == "__main__":
    unittest.main()
