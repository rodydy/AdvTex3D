import unittest

import torch

from adv3d import (
    block_camouflage_loss,
    non_printable_loss,
    patch_average_gradient,
    total_variation,
)


def legacy_total_variation(value: torch.Tensor) -> torch.Tensor:
    batch_size, _, height, width = value.shape
    vertical = (value[:, :, 1:] - value[:, :, : height - 1]).square().sum()
    horizontal = (value[:, :, :, 1:] - value[:, :, :, : width - 1]).square().sum()
    return 2 * (
        vertical / ((height - 1) * width) + horizontal / (height * (width - 1))
    ) / batch_size


def legacy_non_printable(value: torch.Tensor, reduction: str) -> torch.Tensor:
    if value.min() >= -1 and value.max() <= 1:
        scaled = value * 255 if value.min() >= 0 else (value + 1) * 127.5
    else:
        scaled = value
    loss = torch.relu(32 - scaled) + torch.relu(scaled - 127)
    loss = loss * ((scaled < 32) | (scaled > 127)).float()
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    return loss


def legacy_block_loss(value: torch.Tensor, n: int = 2):
    channels, height, width = value.shape
    block_height, block_width = height // n, width // n
    stats = []
    for row in range(n):
        for column in range(n):
            block = value[
                :,
                row * block_height : (row + 1) * block_height,
                column * block_width : (column + 1) * block_width,
            ]
            stats.append(
                torch.cat(
                    (block.mean(dim=(1, 2)), block.var(dim=(1, 2), unbiased=False)),
                    dim=0,
                )
            )
    stats = torch.stack(stats).view(n, n, -1)
    similarity = (
        (stats[:, :-1] - stats[:, 1:]).square().mean()
        + (stats[:-1] - stats[1:]).square().mean()
    ) / 2
    global_variance = stats.view(-1, stats.shape[-1]).var(dim=0).mean()
    diversity = torch.relu(0.05 - global_variance)
    return similarity + 0.1 * diversity, similarity, diversity, global_variance


class RegularizerTest(unittest.TestCase):
    def test_total_variation_matches_legacy_value_and_gradient(self) -> None:
        generator = torch.Generator().manual_seed(31)
        texture = torch.rand((5, 4, 3), generator=generator)
        mask = torch.randint(0, 2, (5, 4, 1), generator=generator).float()
        actual_input = texture.clone().requires_grad_(True)
        expected_input = texture.clone().requires_grad_(True)

        actual = total_variation(actual_input, mask)
        expected_nchw = (expected_input * mask).permute(2, 0, 1).unsqueeze(0)
        expected = legacy_total_variation(expected_nchw)
        actual.backward()
        expected.backward()

        self.assertTrue(torch.allclose(actual, expected))
        self.assertTrue(torch.allclose(actual_input.grad, expected_input.grad))
        self.assertEqual(float(total_variation(torch.ones(1, 1, 3))), 0.0)

    def test_non_printable_matches_legacy_ranges_reductions_and_gradients(self) -> None:
        base = torch.tensor(
            [
                [[-0.75, -0.2, 0.0], [0.25, 0.8, 1.0]],
                [[0.1, 0.4, 0.6], [0.9, 0.3, 0.7]],
            ]
        )
        mask = torch.tensor([[[1.0], [0.0]], [[1.0], [1.0]]])
        for scale_name, texture in (
            ("unit", base),
            ("signed", base * 2 - 1),
            ("byte", base * 255),
        ):
            for reduction in ("mean", "sum"):
                with self.subTest(scale=scale_name, reduction=reduction):
                    actual_input = (texture * mask).clone().requires_grad_(True)
                    expected_input = (texture * mask).clone().requires_grad_(True)
                    actual = non_printable_loss(actual_input, reduction=reduction)
                    expected = legacy_non_printable(
                        expected_input.permute(2, 0, 1).unsqueeze(0),
                        reduction,
                    )
                    actual.backward()
                    expected.backward()
                    self.assertTrue(torch.allclose(actual, expected))
                    self.assertTrue(torch.allclose(actual_input.grad, expected_input.grad))
        self.assertEqual(
            non_printable_loss(base, reduction="none").shape,
            base.shape,
        )

    def test_block_loss_matches_legacy_value_components_and_gradient(self) -> None:
        generator = torch.Generator().manual_seed(44)
        texture = torch.rand((5, 4, 3), generator=generator)
        actual_input = texture.clone().requires_grad_(True)
        expected_input = texture.clone().requires_grad_(True)

        actual = block_camouflage_loss(actual_input, n_blocks=2)
        expected, similarity, diversity, global_variance = legacy_block_loss(
            expected_input.permute(2, 0, 1)
        )
        actual.total.backward()
        expected.backward()

        self.assertTrue(torch.allclose(actual.total, expected))
        self.assertTrue(torch.allclose(actual.components["similarity"], similarity))
        self.assertTrue(torch.allclose(actual.components["diversity"], diversity))
        self.assertTrue(torch.allclose(actual.components["global_variance"], global_variance))
        self.assertTrue(torch.allclose(actual_input.grad, expected_input.grad))

    def test_patch_average_gradient_matches_legacy_including_edges(self) -> None:
        generator = torch.Generator().manual_seed(57)
        gradient = torch.rand((5, 4, 3), generator=generator)
        expected_input = gradient.permute(2, 0, 1).clone()
        expected = expected_input.clone()
        for row in range(0, 5, 3):
            for column in range(0, 4, 3):
                patch = expected_input[:, row : row + 3, column : column + 3]
                expected[:, row : row + 3, column : column + 3] = patch.mean(
                    dim=(1, 2),
                    keepdim=True,
                )

        actual = patch_average_gradient(gradient, 3)

        self.assertTrue(torch.equal(actual, expected.permute(1, 2, 0)))
        with self.assertRaisesRegex(ValueError, "patch_size"):
            patch_average_gradient(gradient, 0)


if __name__ == "__main__":
    unittest.main()
