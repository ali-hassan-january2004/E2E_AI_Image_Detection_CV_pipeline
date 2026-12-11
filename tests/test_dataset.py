import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from src.dataset import create_tiny_genimage_dataloaders, index_images, loader


class FakeStream:
    def __init__(self, rows):
        self.rows = rows
        self.shuffle_options = None

    def shuffle(self, seed, buffer_size):
        self.shuffle_options = (seed, buffer_size)
        return self

    def __iter__(self):
        return iter(self.rows)


class TestTinyGenImageLoader(unittest.TestCase):
    def test_builds_streaming_binary_batches_and_preserves_generator(self):
        image = Image.new("RGB", (4, 3), color=(100, 120, 140))
        train_stream = FakeStream(
            [{"image": image, "label": 0, "generator": 0},
             {"image": image, "label": 1, "generator": 3}]
        )
        validation_stream = FakeStream(
            [{"image": image, "label": 0, "generator": 0}]
        )

        with patch(
            "src.dataset.load_dataset",
            side_effect=[train_stream, validation_stream],
        ) as load_dataset_mock:
            train_loader, validation_loader = create_tiny_genimage_dataloaders(
                batch_size=2, image_size=8, shuffle_buffer_size=32
            )

        train_batch = next(iter(train_loader))
        validation_batch = next(iter(validation_loader))

        self.assertEqual(load_dataset_mock.call_count, 2)
        self.assertEqual(load_dataset_mock.call_args_list[0].kwargs["streaming"], True)
        self.assertEqual(train_stream.shuffle_options, (42, 32))
        self.assertEqual(tuple(train_batch["image"].shape), (2, 3, 8, 8))
        self.assertEqual(train_batch["label"].tolist(), [0, 1])
        self.assertEqual(train_batch["generator"].tolist(), [0, 3])
        self.assertEqual(validation_batch["label"].tolist(), [0])

    def test_rejects_invalid_loader_options(self):
        with self.assertRaisesRegex(ValueError, "batch_size"):
            create_tiny_genimage_dataloaders(batch_size=0)

    def test_indexes_cifake_splits_and_loads_a_batch(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            for split in ("train", "test"):
                for class_name in ("REAL", "FAKE"):
                    class_dir = root / split / class_name
                    class_dir.mkdir(parents=True)
                    Image.new("RGB", (32, 32), color="red").save(class_dir / "sample.png")

            frame = index_images(root)
            self.assertEqual(len(frame), 4)
            self.assertEqual(frame.groupby("source").size().to_dict(), {"test": 2, "train": 2})
            self.assertEqual(
                set(zip(frame.source, frame.label)),
                {("train", 0), ("train", 1), ("test", 0), ("test", 1)},
            )
            sample_batch = next(iter(loader(frame, batch_size=4)))

        self.assertEqual(tuple(sample_batch[0].shape), (4, 3, 224, 224))
        self.assertEqual(sorted(sample_batch[1].tolist()), [0, 0, 1, 1])


if __name__ == "__main__":
    unittest.main()
