import random

from PIL import Image, ImageFilter
from torchvision import transforms as T

from . import config
from .utils import jpeg

to_tensor = T.Compose([T.ToTensor(), T.Normalize(config.MEAN, config.STD)])


def augment(img):
    if random.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    if random.random() < 0.3:
        img = jpeg(img, random.randint(60, 95))
    if random.random() < 0.15:
        img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.2)))
    return img


def _jpeg_50(img):
    return jpeg(img, 50)


def _blur(img):
    return img.filter(ImageFilter.GaussianBlur(1.5))


def _downscale(img):
    return img.resize((img.width // 2, img.height // 2)).resize(img.size)


# Named functions, not lambdas, so DataLoader workers can pickle them on Windows.
CORRUPTIONS = {"clean": None, "jpeg_50": _jpeg_50, "blur": _blur, "downscale": _downscale}
