import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from PIL import Image

from src import config
from src.cnn import SmallCNN
from src.package_model import run as package_model
from src.predict import predict_image


class TestModelPackaging(unittest.TestCase):
    def test_exported_package_can_predict_an_image(self):
        with TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            model = SmallCNN().eval()
            torch.save(model.state_dict(), output_dir / "cnn_scratch.pt")
            (output_dir / "final.json").write_text(
                json.dumps({"model": "cnn_scratch", "threshold": 0.5}),
                encoding="utf-8",
            )
            sample_path = output_dir / "sample.png"
            Image.new("RGB", (32, 32), (100, 140, 180)).save(sample_path)

            with patch.object(config, "OUT_DIR", output_dir):
                package_model()
                prediction = predict_image(sample_path)

            self.assertTrue((output_dir / "model.onnx").is_file())
            self.assertTrue((output_dir / "model_package.zip").is_file())
            self.assertIn(prediction["label"], {"real", "ai"})
            self.assertGreaterEqual(prediction["p_ai"], 0.0)
            self.assertLessEqual(prediction["p_ai"], 1.0)


if __name__ == "__main__":
    unittest.main()
