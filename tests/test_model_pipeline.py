from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
import pandas as pd

from src import config
from src.audit import run as run_audit
from src.eda import run as run_eda
from src.split import run as run_split


class TestModelPipeline(unittest.TestCase):
    def test_audit_eda_and_split_run_on_cifake_layout(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            raw_dir = root / "raw"
            output_dir = root / "output"
            output_dir.mkdir()

            for split in ("train", "test"):
                for label, class_name in ((0, "REAL"), (1, "FAKE")):
                    class_dir = raw_dir / split / class_name
                    class_dir.mkdir(parents=True)
                    for index in range(10):
                        split_offset = 101 if split == "test" else 0
                        color = (
                            (index * 17 + label * 83 + split_offset) % 256,
                            (index * 29 + label * 47 + split_offset) % 256,
                            (index * 41 + label * 19 + split_offset) % 256,
                        )
                        Image.new("RGB", (32, 32), color=color).save(
                            class_dir / f"{index}.png"
                        )

            with (
                patch.object(config, "CIFAKE_DATA", raw_dir),
                patch.object(config, "OUT_DIR", output_dir),
            ):
                run_audit()
                run_eda()
                run_split()

            clean = pd.read_csv(output_dir / "clean.csv")
            manifest = pd.read_csv(output_dir / "manifest.csv")
            self.assertEqual(len(clean), 40)
            self.assertEqual(
                manifest.groupby(["split", "label"]).size().to_dict(),
                {
                    ("test_cifake", 0): 10,
                    ("test_cifake", 1): 10,
                    ("train", 0): 8,
                    ("train", 1): 8,
                    ("val", 0): 2,
                    ("val", 1): 2,
                },
            )
            self.assertTrue((output_dir / "eda_counts.png").is_file())
            self.assertTrue((output_dir / "eda_samples.png").is_file())


if __name__ == "__main__":
    unittest.main()
