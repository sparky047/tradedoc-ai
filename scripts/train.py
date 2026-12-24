"""Two-stage transfer learning: train the head, then fine-tune layer4 at a lower learning rate."""
import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from tradedoc import config  # noqa: E402
from tradedoc.classification.inference import DocumentClassifier  # noqa: E402
from tradedoc.classification.model import EVAL_TRANSFORM, TRAIN_TRANSFORM, build_model, to_pil  # noqa: E402


class PageDataset(Dataset):
    """One item is (image tensor [3, 224, 224], class index)."""

    def __init__(self, data_dir: Path, split: str, versions: tuple, transform):
        manifest = json.loads((data_dir / "split_manifest.json").read_text())["transactions"]
        self.items, self.transform = [], transform
        for entry in manifest:
            if entry["split"] != split:
                continue
            for category in entry["documents"]:
                for version in versions:
                    name = f"{category}_{version}.{'png' if version == 'clean' else 'jpg'}"
                    path = data_dir / "transactions" / entry["transaction_id"] / name
                    # Images are shrunk once and cached in memory to keep CPU epochs fast.
                    image = to_pil(np.array(Image.open(path).convert("RGB"))).resize((320, 448))
                    self.items.append((image, config.CATEGORIES.index(category)))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        image, label = self.items[index]
        return self.transform(image), label


def run_epoch(model, loader, loss_fn, optimizer=None, frozen=False) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training and not frozen)  # frozen stage keeps batch-norm statistics fixed
    total, correct, seen = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            logits = model(images)            # forward pass, shape [batch, 4]
            loss = loss_fn(logits, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()               # backpropagation
                optimizer.step()
            total += loss.item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
            seen += len(labels)
    return total / seen, correct / seen


def evaluate(classifier: DocumentClassifier, data_dir: Path, split: str, version: str) -> dict:
    loader = DataLoader(PageDataset(data_dir, split, (version,), EVAL_TRANSFORM), batch_size=16)
    truth, predicted, confidence = [], [], []
    with torch.inference_mode():
        for images, labels in loader:
            best = torch.softmax(classifier.model(images), dim=1).max(dim=1)
            truth += labels.tolist()
            predicted += best.indices.tolist()
            confidence += best.values.tolist()
    labels = list(range(len(config.CATEGORIES)))
    report = classification_report(truth, predicted, labels=labels, target_names=config.CATEGORIES,
                                   output_dict=True, zero_division=0)
    return {"support": len(truth), "accuracy": accuracy_score(truth, predicted),
            "macro_precision": report["macro avg"]["precision"], "macro_recall": report["macro avg"]["recall"],
            "macro_f1": report["macro avg"]["f1-score"],
            "per_class": {c: report[c] for c in config.CATEGORIES},
            "confusion_matrix": confusion_matrix(truth, predicted, labels=labels).tolist(),
            "below_threshold": sum(c < config.CONFIDENCE_THRESHOLD for c in confidence)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=config.DATA_DIR)
    parser.add_argument("--head-epochs", type=int, default=6)
    parser.add_argument("--finetune-epochs", type=int, default=8)
    args = parser.parse_args()
    random.seed(config.SEED)
    np.random.seed(config.SEED)
    torch.manual_seed(config.SEED)

    train = DataLoader(PageDataset(args.data, "train", ("clean", "degraded"), TRAIN_TRANSFORM),
                       batch_size=16, shuffle=True)
    val = DataLoader(PageDataset(args.data, "val", ("clean", "degraded"), EVAL_TRANSFORM), batch_size=16)
    loss_fn = nn.CrossEntropyLoss()  # classes are balanced, so no class weights
    model = build_model(pretrained=True)
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.fc.parameters():
        parameter.requires_grad = True

    history, best, started = [], (-1.0, float("inf")), time.time()
    config.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    for stage, epochs, rate in (("head", args.head_epochs, 1e-3), ("finetune", args.finetune_epochs, 1e-4)):
        if stage == "finetune":
            for parameter in model.layer4.parameters():
                parameter.requires_grad = True
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=rate,
                                      weight_decay=1e-2)
        for epoch in range(1, epochs + 1):
            train_loss, train_acc = run_epoch(model, train, loss_fn, optimizer, frozen=stage == "head")
            val_loss, val_acc = run_epoch(model, val, loss_fn)
            history.append({"stage": stage, "epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc,
                            "val_loss": val_loss, "val_accuracy": val_acc})
            print(f"{stage:8s} {epoch}: train {train_loss:.3f}/{train_acc:.3f}  val {val_loss:.3f}/{val_acc:.3f}",
                  flush=True)
            if (val_acc, -val_loss) > (best[0], -best[1]):  # keep the best validation model
                best = (val_acc, val_loss)
                state = {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}
                torch.save({"classes": config.CATEGORIES, "state_dict": state}, config.MODEL_PATH)

    seconds = round(time.time() - started)
    classifier = DocumentClassifier(config.MODEL_PATH)
    results = {"training_seconds": seconds, "train_images": len(train.dataset), "best_val_accuracy": best[0],
               "history": history,
               "evaluation": {f"{split}_{version}": evaluate(classifier, args.data, split, version)
                              for split in ("test_seen", "test_unseen") for version in ("clean", "degraded")}}
    reports = config.ROOT / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "classification.json").write_text(json.dumps(results, indent=2))
    for name, m in results["evaluation"].items():
        print(f"{name}: accuracy {m['accuracy']:.3f} macro-F1 {m['macro_f1']:.3f} n={m['support']}")
    print(f"Saved {config.MODEL_PATH} ({seconds}s)")


if __name__ == "__main__":
    main()
