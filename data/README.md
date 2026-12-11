# Datasets

All datasets are public and either de-identified, synthetic, or expert-curated. **No PHI/PII.**
Large corpora are git-ignored — download them locally into this folder.

Dataset citations and download sources are in the root README's
[Dataset References](../README.md#-dataset-references) section.

## Start here: MedAESQA (primary evaluation set)
- **What:** 40 health questions, each with 1 expert answer + 30 machine answers, 7,651 evidence
  excerpts, and **human accuracy / evidence-support judgments**. Expert "nuggets" = atomic facts.
- **Use:** Verifier calibration (human labels), Extractor gold (nuggets), faithfulness evaluation.
  **Evaluation only — 40 questions is too small to train on.**
- **License:** CC BY 4.0.
- **Local file:** `data/MedAESQA/medaesqa_v1.json`.
- `MedAESQA_methods_M1-M30.xlsx` (in this folder) documents how each of the 30 machine answers
  was generated (query, retrieval, reranking, generation, citations) — reference only.

> ⚠️ The exact JSON field names (e.g. `expert_curated_nuggets`) are taken from the paper; confirm
> them against the downloaded `medaesqa_v1.json` before wiring code to specific keys.

## Simplification corpora (the readability core)
- **PLABA** — professional ↔ plain-language pairs. Gold pairs for the Simplifier,
  stored under `data/PLABA/`. **Research use — do not redistribute.**
- **MTSamples** — ~5,000 de-identified transcribed reports. Source documents to
  simplify. De-identified — handle with care, don't re-post raw records.
  The project adjudicated and independent scratch/dev/test records are stored under
  `data/MTSamples/`.

## Rules of the road
1. **Freeze your gold set.** Once you curate/annotate examples, version them and stop editing.
2. **Report every headline number on the frozen set.**
3. **Never commit raw datasets or API keys** — this folder is git-ignored by design.
