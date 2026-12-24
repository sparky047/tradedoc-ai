"""Compare preprocessing strategies and Tesseract modes on the VALIDATION split only."""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OMP_THREAD_LIMIT", "1")

import cv2  # noqa: E402

from tradedoc import config  # noqa: E402
from tradedoc.extraction.extractor import extract  # noqa: E402
from tradedoc.ocr.engine import run_ocr  # noqa: E402


def score(job: tuple) -> tuple[int, int]:
    folder, category, truth, strategy, psm = job
    image = cv2.cvtColor(cv2.imread(str(folder / f"{category}_degraded.jpg")), cv2.COLOR_BGR2RGB)
    fields = extract(category, run_ocr([image], strategy, psm))
    present = [name for name in fields if truth.get(name) is not None]
    return sum(fields[n].value == truth[n] for n in present), len(present)


def main() -> None:
    manifest = json.loads((config.DATA_DIR / "split_manifest.json").read_text())["transactions"]
    jobs = []
    for entry in manifest:
        if entry["split"] != "val":
            continue
        folder = config.DATA_DIR / "transactions" / entry["transaction_id"]
        truth = json.loads((folder / "ground_truth.json").read_text())["documents"]
        jobs += [(folder, category, fields) for category, fields in truth.items()]
    results = {}
    with ProcessPoolExecutor() as pool:
        for strategy, psm in product(["basic", "median", "standard", "otsu", "adaptive"], [3, 4, 6]):
            scores = list(pool.map(score, [(*job, strategy, psm) for job in jobs]))
            results[f"{strategy}/psm{psm}"] = round(sum(s[0] for s in scores) / sum(s[1] for s in scores), 4)
            print(f"{strategy:9s} psm {psm}: field accuracy {results[f'{strategy}/psm{psm}']:.4f}", flush=True)
    out = config.ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / "ocr_setting_selection_val.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
