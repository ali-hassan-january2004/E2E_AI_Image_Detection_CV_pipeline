import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

from fastapi.testclient import TestClient

from api import main
from src import config


class TestApi(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(main.app)

    def test_predict_returns_frontend_contract(self):
        with (
            patch.object(main, "ensure_model"),
            patch.object(
                main,
                "predict_image",
                return_value={"label": "ai", "p_ai": 0.93},
            ),
            patch.object(
                main,
                "load_json",
                return_value={"model": "resnet18", "threshold": 0.5},
            ),
        ):
            response = self.client.post(
                "/predict",
                files={"file": ("sample.png", b"image", "image/png")},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "label": "ai",
                "fake_probability": 0.93,
                "probability_ai": 0.93,
                "model": "resnet18",
                "gradcam": None,
            },
        )

    def test_predict_reports_missing_model_package(self):
        with patch.object(
            main,
            "ensure_model",
            side_effect=FileNotFoundError("Model package not found"),
        ):
            response = self.client.post(
                "/predict",
                files={"file": ("sample.png", b"image", "image/png")},
            )

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["detail"], "Model package not found")

    def test_predict_rejects_unsupported_type(self):
        response = self.client.post(
            "/predict",
            files={"file": ("sample.txt", b"text", "text/plain")},
        )

        self.assertEqual(response.status_code, 415)

    def test_ensure_model_extracts_package(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            output_dir = root / "pipeline"
            package_path = root / "model_package.zip"
            with zipfile.ZipFile(package_path, "w") as package:
                package.writestr("model.onnx", b"onnx")
                package.writestr(
                    "model_config.json",
                    json.dumps({"model": "resnet18"}),
                )

            with (
                patch.object(config, "OUT_DIR", output_dir),
                patch.object(main, "MODEL_PACKAGE", package_path),
            ):
                main.ensure_model()

            self.assertEqual((output_dir / "model.onnx").read_bytes(), b"onnx")
            self.assertEqual(
                json.loads((output_dir / "model_config.json").read_text()),
                {"model": "resnet18"},
            )


if __name__ == "__main__":
    unittest.main()
