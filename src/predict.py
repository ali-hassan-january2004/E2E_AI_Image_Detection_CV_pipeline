import argparse

import numpy as np
import onnxruntime as ort

from .utils import load_json, load_rgb
from . import config


def predict_image(path):
    """path may also be a file-like object, e.g. an upload."""
    cfg = load_json("model_config.json")
    x = np.asarray(load_rgb(path, cfg["size"]), dtype=np.float32) / 255
    x = ((x - cfg["mean"]) / cfg["std"]).transpose(2, 0, 1)[None].astype(np.float32)
    session = ort.InferenceSession(str(config.OUT_DIR / "model.onnx"),
                                   providers=["CPUExecutionProvider"])
    logits = session.run(None, {"image": x})[0][0]
    exp = np.exp(logits - logits.max())
    p_ai = float(exp[1] / exp.sum())
    return dict(label="ai" if p_ai >= cfg["threshold"] else "real", p_ai=p_ai)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    print(predict_image(parser.parse_args().image))
