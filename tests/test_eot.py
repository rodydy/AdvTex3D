import unittest

import torch

from adv3d import (
    BrightnessTransform,
    Compose,
    CompositedBatch,
    DetectionTarget,
    GaussianBlurTransform,
    GaussianNoiseTransform,
    RandomHorizontalFlipTransform,
    RandomRotationTransform,
)


def make_batch(*, requires_grad: bool = False) -> CompositedBatch:
    object_mask = torch.zeros(1, 1, 5, 5)
    object_mask[0, 0, 1:4, 1:4] = 1
    images = object_mask.repeat(1, 3, 1, 1).requires_grad_(requires_grad)
    target = DetectionTarget(
        boxes=torch.tensor([[0.5, 0.25, 0.2, 0.4]]),
        labels=torch.tensor([2]),
        source="mask",
    )
    return CompositedBatch(images, (target,), object_mask)


class ImageEotTest(unittest.TestCase):
    def test_brightness_scales_images_without_changing_annotations(self) -> None:
        batch = make_batch()
        batch.images = torch.full_like(batch.images, 0.5)
        original_target = batch.targets[0]

        output = BrightnessTransform((1.2, 1.2)).apply(batch)

        self.assertTrue(torch.allclose(output.images, torch.full_like(batch.images, 0.6)))
        self.assertIs(output.object_mask, batch.object_mask)
        self.assertIs(output.targets[0], original_target)
        self.assertEqual(output.metadata["eot"][0]["parameters"]["factors"], [1.2])

    def test_noise_is_reproducible_and_preserves_annotations(self) -> None:
        batch = make_batch()
        transform = GaussianNoiseTransform((0.05, 0.05))

        first = transform.apply(batch, generator=torch.Generator().manual_seed(19))
        second = transform.apply(batch, generator=torch.Generator().manual_seed(19))
        zero = GaussianNoiseTransform((0.0, 0.0)).apply(batch)

        self.assertTrue(torch.equal(first.images, second.images))
        self.assertFalse(torch.equal(first.images, batch.images))
        self.assertTrue(torch.equal(zero.images, batch.images))
        self.assertIs(first.object_mask, batch.object_mask)
        self.assertIs(first.targets[0], batch.targets[0])
        self.assertTrue(0 <= first.images.min() <= first.images.max() <= 1)

    def test_gaussian_blur_spreads_intensity_without_moving_boxes(self) -> None:
        batch = make_batch()
        original_target = batch.targets[0]

        output = GaussianBlurTransform(3, (1.0, 1.0)).apply(batch)

        self.assertEqual(float(output.images[0, 0, 2, 2]), 1.0)
        self.assertGreater(float(output.images[0, 0, 0, 2]), 0.0)
        self.assertLess(float(output.images[0, 0, 0, 2]), 1.0)
        self.assertIs(output.object_mask, batch.object_mask)
        self.assertIs(output.targets[0], original_target)

    def test_horizontal_flip_updates_images_masks_and_boxes(self) -> None:
        batch = make_batch()
        batch.targets[0].boxes[0, 0] = 0.2

        output = RandomHorizontalFlipTransform(1.0).apply(batch)
        skipped = RandomHorizontalFlipTransform(0.0).apply(batch)

        self.assertTrue(torch.equal(output.images, torch.flip(batch.images, [-1])))
        self.assertTrue(torch.equal(output.object_mask, torch.flip(batch.object_mask, [-1])))
        self.assertAlmostEqual(float(output.targets[0].boxes[0, 0]), 0.8)
        self.assertEqual(output.targets[0].labels.tolist(), [2])
        self.assertTrue(torch.equal(skipped.images, batch.images))
        self.assertTrue(torch.equal(skipped.targets[0].boxes, batch.targets[0].boxes))

    def test_rotation_synchronizes_images_masks_and_box_corners(self) -> None:
        batch = make_batch()

        output = RandomRotationTransform((90.0, 90.0)).apply(batch)

        self.assertTrue(torch.allclose(
            output.targets[0].boxes,
            torch.tensor([[0.75, 0.5, 0.4, 0.2]]),
            atol=1e-6,
        ))
        self.assertEqual(output.targets[0].labels.tolist(), [2])
        self.assertTrue(torch.allclose(output.images[:, 0], output.object_mask[:, 0], atol=1e-6))
        self.assertEqual(output.targets[0].metadata["dropped_boxes"], 0)
        self.assertEqual(output.metadata["eot"][0]["parameters"]["degrees"], 90.0)

    def test_rotation_is_reproducible_and_handles_empty_targets(self) -> None:
        batch = make_batch()
        batch.targets = (DetectionTarget(torch.empty(0, 4), torch.empty(0, dtype=torch.long)),)
        transform = RandomRotationTransform((-20.0, 20.0))

        first = transform.apply(batch, generator=torch.Generator().manual_seed(7))
        second = transform.apply(batch, generator=torch.Generator().manual_seed(7))

        self.assertTrue(torch.equal(first.images, second.images))
        self.assertTrue(torch.equal(first.object_mask, second.object_mask))
        self.assertEqual(first.targets[0].boxes.shape, (0, 4))
        self.assertEqual(first.targets[0].labels.shape, (0,))

    def test_ordered_image_composition_preserves_gradient(self) -> None:
        batch = make_batch(requires_grad=True)
        transform = Compose(
            [
                BrightnessTransform((1.1, 1.1)),
                GaussianBlurTransform(3, (0.8, 0.8)),
                RandomRotationTransform((20.0, 20.0)),
            ]
        )

        output = transform.apply(batch)
        output.images.mean().backward()

        self.assertIsNotNone(batch.images.grad)
        self.assertTrue(torch.isfinite(batch.images.grad).all())
        self.assertEqual(
            [entry["transform"] for entry in output.metadata["eot"]],
            ["BrightnessTransform", "GaussianBlurTransform", "RandomRotationTransform"],
        )

    def test_invalid_transform_configuration_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "odd integer"):
            GaussianBlurTransform(4, (1.0, 1.0))
        with self.assertRaisesRegex(ValueError, "positive"):
            GaussianBlurTransform(3, (0.0, 1.0))
        with self.assertRaisesRegex(ValueError, "probability"):
            RandomHorizontalFlipTransform(1.1)


if __name__ == "__main__":
    unittest.main()
