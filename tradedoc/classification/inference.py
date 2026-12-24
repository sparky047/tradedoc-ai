"""Load the saved checkpoint once and classify page images."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from tradedoc import config
from tradedoc.classification.model import EVAL_TRANSFORM, build_model, to_pil


class DocumentClassifier:
    def __init__(self, path: Path | str = config.MODEL_PATH):
        if not Path(path).exists():
            raise FileNotFoundError(f"No trained model at {path}. Run: python scripts/train.py")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.classes = checkpoint["classes"]
        self.model = build_model()
        # Weights are stored in half precision to keep the file small.
        self.model.load_state_dict({k: v.float() if v.is_floating_point() else v
                                    for k, v in checkpoint["state_dict"].items()})
        self.model.eval()

    def predict(self, image: np.ndarray, threshold: float = config.CONFIDENCE_THRESHOLD) -> dict:
        batch = EVAL_TRANSFORM(to_pil(image)).unsqueeze(0)  # shape [1, 3, 224, 224]
        with torch.inference_mode():
            probabilities = torch.softmax(self.model(batch), dim=1)[0]
        confidence, index = probabilities.max(dim=0)
        return {"category": self.classes[int(index)], "confidence": round(float(confidence), 4),
                "needs_review": float(confidence) < threshold,
                "probabilities": {c: round(float(p), 4) for c, p in zip(self.classes, probabilities)}}


@lru_cache(maxsize=1)
def get_classifier() -> DocumentClassifier:
    return DocumentClassifier()
