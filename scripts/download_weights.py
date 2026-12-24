"""Fetch the ImageNet ResNet18 weights used for training and verify their hash (retraining only)."""
import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from tradedoc import config  # noqa: E402

URL = ("https://github.com/rwightman/pytorch-pretrained-gluonresnet/releases/download/v0.1/"
       "gluon_resnet18_v1b-0757602b.pth")
SHA256 = "0757602bc0cc4063d34cdcc0600dfb12fb2756f7d51f36beb7196e46d9473895"


def main() -> None:
    config.PRETRAINED_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp = config.PRETRAINED_PATH.with_suffix(".download")
    urllib.request.urlretrieve(URL, temp)
    if hashlib.sha256(temp.read_bytes()).hexdigest() != SHA256:
        temp.unlink()
        raise SystemExit("Hash mismatch; download rejected.")
    # The file predates PyTorch's safe format; unpickle only because the exact hash was verified.
    state = torch.load(temp, map_location="cpu", weights_only=False)
    torch.save(dict(state), config.PRETRAINED_PATH)
    temp.unlink()
    print(f"Saved {config.PRETRAINED_PATH}")


if __name__ == "__main__":
    main()
