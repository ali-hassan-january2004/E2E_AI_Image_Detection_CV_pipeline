"""Focused checks for leakage-free CIFAKE splitting."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from src import config
from src.split import run


class TestSplit(unittest.TestCase):
    def test_preserves_official_test_and_splits_training_per_class(self):
        rows = []
        for label in (0, 1):
            for index in range(20):
                rows.append(
                    {
                        "path": f"train-{label}-{index}.png",
                        "source": "train",
                        "label": label,
                        "md5": f"train-{label}-{index}",
                    }
                )
            for index in range(5):
                rows.append(
                    {
                        "path": f"test-{label}-{index}.png",
                        "source": "test",
                        "label": label,
                        "md5": f"test-{label}-{index}",
                    }
                )

        with TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            pd.DataFrame(rows).to_csv(output_dir / "clean.csv", index=False)
            with patch.object(config, "OUT_DIR", output_dir):
                run()
            manifest = pd.read_csv(output_dir / "manifest.csv")

        self.assertEqual(set(manifest.loc[manifest.source == "test", "split"]), {"test_cifake"})
        for label in (0, 1):
            train_count = len(manifest[(manifest.source == "train") & (manifest.split == "train") & (manifest.label == label)])
            validation_count = len(manifest[(manifest.source == "train") & (manifest.split == "val") & (manifest.label == label)])
            self.assertEqual(train_count + validation_count, 20)
            self.assertGreater(train_count, 0)
            self.assertGreater(validation_count, 0)
        self.assertTrue(manifest.md5.is_unique)


if __name__ == "__main__":
    unittest.main()
