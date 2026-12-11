import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from . import config
from .evaluate import arch_of, load_model
from .transforms import to_tensor
from .utils import device, load_json, load_rgb, read_csv

LAYERS = {"cnn_scratch": lambda m: m.features[-1], "resnet18": lambda m: m.layer4}


def gradcam(model, layer, path):
    store = {}

    def hook(_module, _inputs, output):
        store["a"] = output
        output.register_hook(lambda g: store.__setitem__("g", g))

    handle = layer.register_forward_hook(hook)
    x = to_tensor(load_rgb(path))[None].to(device()).requires_grad_()
    out = model(x)
    handle.remove()
    model.zero_grad()
    out[0, out.argmax(1).item()].backward()
    cam = torch.relu((store["g"].mean((2, 3), keepdim=True) * store["a"]).sum(1))[None]
    cam = nn.functional.interpolate(cam, config.IMG_SIZE, mode="bilinear")[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.detach().cpu().numpy(), torch.softmax(out, 1)[0, 1].item()


def run(n=8):
    name = load_json("final.json")["model"]
    arch = arch_of(name)
    if arch not in LAYERS:
        print(f"Grad-CAM supports CNNs only, skipping {arch}.")
        return
    model = load_model(name)
    df = read_csv("manifest.csv")
    test = df[df.split.str.startswith("test")]
    picks = test.sample(min(n, len(test)), random_state=config.SEED)
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for a in axes.ravel():
        a.axis("off")
    for a, r in zip(axes.ravel(), picks.itertuples()):
        cam, p = gradcam(model, LAYERS[arch](model), r.path)
        a.imshow(load_rgb(r.path))
        a.imshow(cam, cmap="jet", alpha=0.4)
        a.set_title(f"true={'AI' if r.label else 'real'} P(AI)={p:.2f}", fontsize=9)
    plt.tight_layout()
    plt.savefig(config.OUT_DIR / "gradcam.png")
    plt.close()


if __name__ == "__main__":
    run()
