"""Evaluate OCR, information extraction and verification on the two test splits."""
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OMP_THREAD_LIMIT", "1")

import cv2  # noqa: E402
import pymupdf  # noqa: E402
import torch  # noqa: E402

from tradedoc import config  # noqa: E402
from tradedoc.dataset.generator import make_transaction  # noqa: E402
from tradedoc.extraction.extractor import ExtractedField, extract, field_names  # noqa: E402
from tradedoc.ocr.engine import Word, group_lines, run_ocr  # noqa: E402
from tradedoc.services.pipeline import analyze  # noqa: E402
from tradedoc.verification.engine import CHECKS, DISCREPANCY, MATCH, NOT_APPLICABLE, summarize, verify  # noqa: E402


def edit_distance(a, b) -> int:
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def reference_text(pdf: Path) -> str:
    """PDF text put into lines by the same grouping used for OCR output."""
    with pymupdf.open(pdf) as document:
        words = [Word(w[4], w[0], w[1], w[2] - w[0], w[3] - w[1], 1.0) for w in document[0].get_text("words")]
    return "\n".join(" ".join(w.text for w in line) for line in group_lines(words))


def load(path: Path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def process(job: tuple) -> dict:
    folder, category = job
    torch.set_num_threads(1)
    reference = " ".join(reference_text(folder / f"{category}.pdf").split())
    clean, degraded = load(folder / f"{category}_clean.png"), load(folder / f"{category}_degraded.jpg")
    out = {"ocr": {}, "extraction": {}}
    conditions = {"clean_no_preprocessing": (clean, "none"), "degraded_no_preprocessing": (degraded, "none"),
                  "degraded_preprocessed": (degraded, "standard")}
    for name, (image, strategy) in conditions.items():
        started = time.time()
        result = run_ocr([image], strategy)
        text = " ".join(result.text.split())
        out["ocr"][name] = {"char_errors": edit_distance(reference, text), "chars": len(reference),
                            "word_errors": edit_distance(reference.split(), text.split()),
                            "words": len(reference.split()), "seconds": time.time() - started}
        # Extraction is scored with the true category so it is measured independently of the classifier.
        out["extraction"][name] = {k: v.to_dict() for k, v in extract(category, result).items()}
    analysis = analyze([degraded], category)  # full pipeline: model, title rule, OCR, extraction
    out["pipeline"] = {"category": analysis.category, "predicted": analysis.predicted_category,
                       "review": bool(analysis.review_reasons),
                       "fields": {k: v.to_dict() for k, v in analysis.fields.items()}}
    return out


def extraction_metrics(rows: list[tuple[dict, dict]]) -> dict:
    """rows: (ground truth fields, extracted fields as dicts) per document."""
    per_field, totals = {}, dict(tp=0, fp=0, fn=0, absent=0, absent_ok=0, flagged_missing=0, parse_errors=0)
    for truth, found in rows:
        for name, item in found.items():
            expected, value = truth.get(name), item["value"]
            stats = per_field.setdefault(name, dict(tp=0, fp=0, fn=0))
            correct = expected is not None and value == expected
            for bucket in (stats, totals):
                bucket["tp"] += correct
                bucket["fp"] += value is not None and not correct
                bucket["fn"] += expected is not None and not correct
            totals["absent"] += expected is None
            totals["absent_ok"] += expected is None and value is None
            totals["flagged_missing"] += value is None
            totals["parse_errors"] += expected is not None and value is None and bool(item["source_text"])

    def prf(s):
        precision = s["tp"] / (s["tp"] + s["fp"]) if s["tp"] + s["fp"] else 0.0
        recall = s["tp"] / (s["tp"] + s["fn"]) if s["tp"] + s["fn"] else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}

    return {**prf(totals), "documents": len(rows), "absent_fields": totals["absent"],
            "absent_correctly_left_empty": totals["absent_ok"],
            "missing_flag_precision": round(totals["absent_ok"] / totals["flagged_missing"], 4)
            if totals["flagged_missing"] else None,
            "normalisation_failures": totals["parse_errors"],
            "per_field": {k: prf(v) for k, v in per_field.items()}}


def truth_fields(transaction: dict) -> dict:
    """Perfect extraction: ground truth wrapped as fully confident fields."""
    documents = {}
    for category, values in transaction["documents"].items():
        documents[category] = {
            name: ExtractedField(name, values.get(name), 1.0, "ground truth" if values.get(name) is not None else "")
            for name in field_names(category)}
    return documents


def verification_metrics(cases: list[tuple[list, dict]]) -> dict:
    """cases: (injected discrepancy types, extracted documents). Positive = DISCREPANCY."""
    counts = {c: dict(tp=0, fp=0, fn=0, tn=0, injected_not_passed=0, clean_sent_to_review=0) for c in CHECKS}
    for injected, documents in cases:
        outcome = summarize(verify(documents))["checks"]
        for check in CHECKS:
            status, positive = outcome.get(check, NOT_APPLICABLE), check in injected
            flagged = status == DISCREPANCY
            counts[check]["tp" if positive and flagged else "fn" if positive else "fp" if flagged else "tn"] += 1
            counts[check]["injected_not_passed"] += positive and status not in (MATCH, NOT_APPLICABLE)
            counts[check]["clean_sent_to_review"] += not positive and status not in (MATCH, NOT_APPLICABLE, DISCREPANCY)
    total = {k: sum(c[k] for c in counts.values()) for k in next(iter(counts.values()))}

    def rates(s):
        tp, fp, fn, tn = s["tp"], s["fp"], s["fn"], s["tn"]
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None
        return {**s, "precision": precision, "recall": recall, "f1": f1,
                "false_positive_rate": fp / (fp + tn) if fp + tn else None,
                "false_negative_rate": fn / (fn + tp) if fn + tp else None}

    return {"transactions": len(cases), "overall": rates(total), "per_check": {k: rates(v) for k, v in counts.items()}}


def main() -> None:
    manifest = json.loads((config.DATA_DIR / "split_manifest.json").read_text())["transactions"]
    report = {"ocr": {}, "extraction": {}, "verification": {}, "pipeline_category": {}}
    with ProcessPoolExecutor() as pool:
        for split in ("test_seen", "test_unseen"):
            entries = [e for e in manifest if e["split"] == split]
            folders = [config.DATA_DIR / "transactions" / e["transaction_id"] for e in entries]
            truths = [json.loads((f / "ground_truth.json").read_text()) for f in folders]
            jobs = [(f, c) for f, t in zip(folders, truths) for c in t["documents"]]
            results = list(pool.map(process, jobs))
            gold = [t["documents"][c] for t in truths for c in t["documents"]]
            report["ocr"][split], report["extraction"][split] = {}, {}
            for condition in results[0]["ocr"]:
                totals = {k: sum(r["ocr"][condition][k] for r in results) for k in results[0]["ocr"][condition]}
                report["ocr"][split][condition] = {
                    "cer": totals["char_errors"] / totals["chars"], "wer": totals["word_errors"] / totals["words"],
                    "seconds_per_page": totals["seconds"] / len(results)}
                report["extraction"][split][condition] = extraction_metrics(
                    [(g, r["extraction"][condition]) for g, r in zip(gold, results)])
            report["pipeline_category"][split] = {
                "model_accuracy": sum(r["pipeline"]["predicted"] == j[1] for r, j in zip(results, jobs)) / len(jobs),
                "with_title_rule_accuracy": sum(r["pipeline"]["category"] == j[1] for r, j in zip(results, jobs))
                / len(jobs),
                "sent_to_review": sum(r["pipeline"]["review"] for r in results), "documents": len(jobs)}
            cases, offset = [], 0
            for truth in truths:
                documents = {}
                for category in truth["documents"]:
                    pipeline = results[offset]["pipeline"]
                    documents[pipeline["category"]] = {k: ExtractedField(**v) for k, v in pipeline["fields"].items()}
                    offset += 1
                cases.append((truth["discrepancies"], documents))
            report["verification"][split] = {
                "A_perfect_fields": verification_metrics([(t["discrepancies"], truth_fields(t)) for t in truths]),
                "B_pipeline_fields": verification_metrics(cases)}
            print(f"finished {split}", flush=True)
    rng = random.Random(2026)
    stress = [make_transaction(i, rng) for i in range(1000)]
    report["verification"]["A_logic_stress_1000"] = verification_metrics(
        [(t["discrepancies"], truth_fields(t)) for t in stress])
    out = config.ROOT / "reports" / "pipeline_evaluation.json"
    out.write_text(json.dumps(report, indent=2))
    for split in ("test_seen", "test_unseen"):
        for condition, m in report["ocr"][split].items():
            e = report["extraction"][split][condition]
            print(f"{split:11s} {condition:26s} CER {m['cer']:.3f} WER {m['wer']:.3f} | field P {e['precision']:.3f} "
                  f"R {e['recall']:.3f} F1 {e['f1']:.3f} | {m['seconds_per_page']:.1f}s/page")
        print("category", report["pipeline_category"][split])
        for name, v in report["verification"][split].items():
            print(split, name, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v["overall"].items()})
    print("stress", report["verification"]["A_logic_stress_1000"]["overall"])
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
