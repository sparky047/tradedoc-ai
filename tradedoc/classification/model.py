"""ResNet18 with a four-class head, plus the image transforms used in training and inference."""
import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

from tradedoc import config

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # ImageNet statistics
TO_TENSOR = [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
EVAL_TRANSFORM = transforms.Compose([transforms.Resize((224, 224), antialias=True), *TO_TENSOR])
# No flips or crops: a mirrored page is unrealistic and a crop can remove the title.
TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224), antialias=True),
    transforms.RandomAffine(degrees=3, translate=(0.04, 0.04), scale=(0.9, 1.05), fill=255),
    transforms.ColorJitter(brightness=0.2, contrast=0.3),
    *TO_TENSOR,
])


def to_pil(image: np.ndarray) -> Image.Image:
    """Grey-then-RGB, so colour cannot become a shortcut. Accepts a 2-D or RGB array."""
    if not isinstance(image, np.ndarray) or image.ndim not in (2, 3) or min(image.shape[:2]) < 32:
        raise ValueError("Classifier input must be an image at least 32 pixels on each side")
    return Image.fromarray(image).convert("L").convert("RGB")


def build_model(pretrained: bool = False) -> nn.Module:
    """pretrained=True loads ImageNet weights (local file first, else torchvision's download)."""
    if pretrained and config.PRETRAINED_PATH.exists():
        model = models.resnet18()
        state = torch.load(config.PRETRAINED_PATH, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=False)
    else:
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, len(config.CATEGORIES))
    return model
