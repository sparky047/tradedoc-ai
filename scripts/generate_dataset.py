"""Generate PDFs, clean and degraded images, ground truth and the split manifest."""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402

from tradedoc import config  # noqa: E402
from tradedoc.dataset.degrade import degrade  # noqa: E402
from tradedoc.dataset.generator import make_transaction  # noqa: E402
from tradedoc.dataset.render import TEMPLATES, pdf_to_images, render_pdf  # noqa: E402

SPLITS = {"train": 40, "val": 12, "test_seen": 14, "test_unseen": 14}


def generate(out: Path, splits: dict = SPLITS, seed: int = config.SEED) -> list[dict]:
    rng = random.Random(seed)
    manifest, index = [], 0
    for split, count in splits.items():
        for _ in range(count):
            index += 1
            transaction = make_transaction(index, rng)
            folder = out / "transactions" / transaction["transaction_id"]
            folder.mkdir(parents=True, exist_ok=True)
            entry = {"transaction_id": transaction["transaction_id"], "split": split, "documents": {}}
            for position, (category, fields) in enumerate(transaction["documents"].items()):
                template = TEMPLATES[3] if split == "test_unseen" else rng.choice(TEMPLATES[:3])
                pdf = folder / f"{category}.pdf"
                render_pdf(category, fields, template, pdf, rng)
                clean = pdf_to_images(pdf)[0]
                bad, params = degrade(clean, seed * 100000 + index * 10 + position)
                cv2.imwrite(str(folder / f"{category}_clean.png"), cv2.cvtColor(clean, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(folder / f"{category}_degraded.jpg"), cv2.cvtColor(bad, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 90])
                entry["documents"][category] = {"template": template, "degradation": params}
            (folder / "ground_truth.json").write_text(json.dumps(transaction, indent=2))
            manifest.append(entry)
    (out / "split_manifest.json").write_text(json.dumps({"seed": seed, "transactions": manifest}, indent=2))
    validate(out)
    return manifest


def validate(out: Path) -> None:
    """Fail loudly on leakage, missing files or a held-out template reaching training."""
    entries = json.loads((out / "split_manifest.json").read_text())["transactions"]
    ids = [e["transaction_id"] for e in entries]
    assert len(ids) == len(set(ids)), "A transaction appears in more than one split"
    for entry in entries:
        folder = out / "transactions" / entry["transaction_id"]
        for category, info in entry["documents"].items():
            for suffix in (".pdf", "_clean.png", "_degraded.jpg"):
                assert (folder / f"{category}{suffix}").exists(), f"Missing {category}{suffix} in {folder.name}"
            assert (info["template"] == "T4") == (entry["split"] == "test_unseen"), "Template leakage"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=config.DATA_DIR)
    args = parser.parse_args()
    result = generate(args.out)
    print(f"Generated {len(result)} transactions ({len(result) * 4} documents) in {args.out}. Validation passed.")
