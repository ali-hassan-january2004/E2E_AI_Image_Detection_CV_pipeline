import zipfile

import numpy as np
import onnxruntime as ort
import torch

from . import config
from .evaluate import arch_of, load_model
from .utils import load_json, save_json


def run():
    final = load_json("final.json")
    model = load_model(final["model"]).cpu()
    onnx_path = config.OUT_DIR / "model.onnx"
    dummy = torch.randn(1, 3, config.IMG_SIZE, config.IMG_SIZE)
    torch.onnx.export(model, dummy, str(onnx_path), input_names=["image"],
                      output_names=["logits"], dynamo=False)

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        expected = model(dummy).numpy()
    assert np.allclose(expected, session.run(None, {"image": dummy.numpy()})[0], atol=1e-3)

    save_json(dict(**final, arch=arch_of(final["model"]), size=config.IMG_SIZE,
                   mean=config.MEAN, std=config.STD, classes=["real", "ai"]), "model_config.json")
    with zipfile.ZipFile(config.OUT_DIR / "model_package.zip", "w") as z:
        for f in ["model.onnx", "model_config.json"]:
            z.write(config.OUT_DIR / f, f)
    print("Saved", config.OUT_DIR / "model_package.zip")


if __name__ == "__main__":
    run()
