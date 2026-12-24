# Learning and interview guide

## Read the code in this order
1. `dataset/generator.py` (what the truth is) 2. `classification/model.py`, `scripts/train.py`
3. `ocr/` 4. `extraction/` 5. `verification/engine.py` 6. `services/`, `api/`, `frontend/`

## PyTorch concepts, tied to this code
| Concept | Meaning here |
|---|---|
| Tensor and shape | a number array; one batch is [16, 3, 224, 224] = images, channels, height, width |
| Dataset / DataLoader | `PageDataset` returns one (image, label); the loader batches and shuffles |
| Transforms | resize, small rotation, brightness, normalise with ImageNet mean and std |
| Forward pass | `model(images)` returns 4 scores (logits) per image |
| Loss | cross-entropy: large when the true class gets low probability |
| Backpropagation | `loss.backward()` computes the gradient of the loss for each trainable weight |
| Optimiser, learning rate | AdamW moves weights against the gradient; the rate sets the step size |
| Transfer learning | start from ImageNet features; replace the 1000-class layer with 4 classes |
| Freezing | `requires_grad = False`; first only the head learns, then `layer4` too |
| Train / eval mode | batch-norm behaves differently; frozen stage keeps its statistics fixed |
| Overfitting | good on familiar data, poor on new data (see the held-out layout) |
| Serialisation | `torch.save(state_dict)`; `weights_only=True` on load avoids running code from a file |
| Inference | `eval()` and `inference_mode()`, then softmax for probabilities |

## Training algorithm
1. Load pretrained weights and replace the head. 2. Freeze all but the head. 3. For each batch: forward,
loss, zero gradients, backward, step. 4. After each epoch measure validation; keep the best checkpoint.
5. Unfreeze layer4, lower the rate, repeat. 6. Evaluate test sets once.

## Questions to prepare
**Why ResNet18?** Small enough for CPU training, with useful pretrained features.

**Your accuracy is 100%. Is that real?** Only on familiar synthetic layouts. On a held-out layout it is 48%.
The model learned layout, so a title rule and a review flag were added. State this plainly.

**Is softmax confidence reliable?** No. A network can be confident and wrong, which is why the title is checked.

**What did preprocessing achieve?** Degraded seen pages went from CER 0.652 to 0.032.

**Why rules and not an LLM for verification?** Repeatable, testable, offline, and every decision cites evidence.

**Recall is only 0.5 on seen layouts. Is the system useful?** It asserts half and refers the rest; none of the
injected errors passed silently on these small test sets. It assists a reviewer and does not replace one.

**Did you tune on test data?** Two changes followed test-page observations (line removal and the review
policy). Both are recorded in EVALUATION.md. A fresh seed is needed for an independent estimate.

**Precision versus recall here?** A false negative (accepting a faulty document) is normally costlier than
an extra manual review, so uncertain cases go to a person.

**Data leakage?** Splitting is by transaction, and one layout is excluded from training.

## Before claiming this project
Run it yourself, change one rule and its test, add one layout, and re-run the evaluation. The code was written
with AI assistance; describe your own contribution accurately and be able to explain each module.
