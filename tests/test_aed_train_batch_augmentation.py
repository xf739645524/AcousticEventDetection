import pathlib
import unittest

import numpy as np


PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = PROJECT_ROOT / "AED_train.py"


class FixedChoiceRandom(object):

    def __init__(self, choices):
        self._choices = iter(choices)

    def choice(self, seq):
        seq = list(seq)
        value = next(self._choices)
        if value not in seq:
            raise AssertionError("%r not available in %r" % (value, seq))
        return value


def load_get_augmented_batches(random_state, mean_targets_per_image):
    source = TRAIN_SCRIPT.read_text()
    start = source.index("def getAugmentedBatches(x, y):")
    end = source.index("\ndef getDatasetChunk(split):", start)
    function_source = source[start:end]

    namespace = {
        "np": np,
        "RANDOM": random_state,
        "MEAN_TARGETS_PER_IMAGE": mean_targets_per_image,
    }
    exec(function_source, namespace)
    return namespace["getAugmentedBatches"]


class GetAugmentedBatchesTests(unittest.TestCase):

    def test_combines_images_until_target_mean_is_reached(self):
        get_augmented_batches = load_get_augmented_batches(
            FixedChoiceRandom([1, 0]),
            1.3,
        )

        x = np.array(
            [
                [[[0.9, 0.3]]],
                [[[0.2, 0.1]]],
                [[[0.1, 0.05]]],
            ],
            dtype=np.float32,
        )
        y = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )

        aug_x, aug_y = get_augmented_batches(x.copy(), y.copy())

        self.assertGreaterEqual(np.mean(np.sum(aug_y, axis=1)), 1.3)
        np.testing.assert_array_equal(aug_y[1], np.array([1.0, 1.0, 0.0], dtype=np.float32))
        self.assertAlmostEqual(float(aug_x[1].max()), 1.0)

    def test_stops_retrying_when_no_pair_can_add_new_labels(self):
        get_augmented_batches = load_get_augmented_batches(
            FixedChoiceRandom([1, 0] * 16),
            1.5,
        )

        x = np.array(
            [
                [[[0.9, 0.3]]],
                [[[0.2, 0.1]]],
                [[[0.1, 0.05]]],
            ],
            dtype=np.float32,
        )
        y = np.array(
            [
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        )

        aug_x, aug_y = get_augmented_batches(x.copy(), y.copy())

        np.testing.assert_array_equal(aug_x, x)
        np.testing.assert_array_equal(aug_y, y)
        self.assertLess(np.mean(np.sum(aug_y, axis=1)), 1.5)

    def test_returns_early_for_tiny_batches(self):
        get_augmented_batches = load_get_augmented_batches(
            FixedChoiceRandom([]),
            2.0,
        )

        x = np.array([[[[0.4, 0.2]]], [[[0.8, 0.1]]]], dtype=np.float32)
        y = np.array(
            [
                [1.0, 0.0],
                [0.0, 1.0],
            ],
            dtype=np.float32,
        )

        aug_x, aug_y = get_augmented_batches(x.copy(), y.copy())

        np.testing.assert_array_equal(aug_x, x)
        np.testing.assert_array_equal(aug_y, y)


if __name__ == "__main__":
    unittest.main()
