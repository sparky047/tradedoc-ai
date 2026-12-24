# Project status (24 December 2026)

## Verified on Linux, Python 3.13
- Dataset generation and validation; training; OCR selection; evaluation.
- 44 tests passed, including upload, database, processing, verification and report, consistent and inconsistent.
- Live backend and all four dashboard pages with no errors; report page checked visually.

## Not verified
- Windows 11 installation and execution (only the availability of pinned Windows wheels was checked).
- Docker image build and containers (registry unreachable); only `docker compose config` passed.
- Performance on real documents.

## Skipped
- Optional local-LLM experiment: not required by the core application and no local model was set up.

## Acceptance criteria (section 25 of the specification)
| Criterion | State |
|---|---|
| Runs locally | Partial: Linux only |
| Classifier trained and evaluated | Passed (poor on the held-out layout) |
| OCR works on supported documents | Passed on synthetic pages |
| Structured extraction | Passed |
| Detects introduced discrepancies | Passed, with many referred for review |
| Explanations | Passed |
| Dashboard shows backend results | Passed |
| Automated tests pass | Passed |
| Docker works | Not verified |
| Documentation matches implementation | Passed on self-review |
| No fabricated claims; no paid service | Passed |

Score: passed 1, partial 0.5, unverified 0. That gives 9.5 of 11, about **86%**.

## Next steps for resuming
1. Run installation and tests on Windows. 2. Build with Docker. 3. Evaluate with a new seed.
4. Improve layout generalisation using validation data only.
