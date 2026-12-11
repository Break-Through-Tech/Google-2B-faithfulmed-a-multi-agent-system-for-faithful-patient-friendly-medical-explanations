# FaithfulMed

FaithfulMed is a project in partnership with Google. It sits at the intersection of two Google-relevant themes — trustworthy generative AI and equitable access to information — and is built on Google's own open stack (Gemini and the Agent Development Kit). FaithfulMed is a Google ADK multi-agent system for turning medical text into faithful, patient-friendly explanations. The project sits at the intersection of health literacy and trustworthy generative AI: it is designed to reduce patient-facing medical jargon while keeping the explanation grounded in the original source material rather than drifting into unsupported or invented claims.

The repository is structured around specialized agents in `agents/`, production orchestration in `agents/production_pipeline.py`, and runtime demos in `agentic_system_demo.py` and `demo/`.

---

### 👥 **Team Members**

| Name             | GitHub Handle | Contribution                                                             |
|------------------|---------------|--------------------------------------------------------------------------|
| Nirmit Bhoyar   | @Nirmit651 | Data preprocessing, Verifier agent, overall project coordination |
| Brenda Romero   | @brendaromero3 | Data preprocessing, Readability agent, Baseline agent  |
| Supriyaa Hejib  | @supriyaahejib | Data preprocessing, Simplifier agent |
| Tabitha Githinji | @GithinjiTabz1 | Data preprocessing, Extractor agent |
| Riya Patel      | @riyampate     | Data preprocessing, Simplifier agent |
| Sameen Chand    | @sameenchand   | Data preprocessing, Refiner agent, interactive demo |

---

## 🎯 Project Highlights

- Developed a Google ADK multi-agent LLM system - Extractor, Simplifier, Verifier, Refiner, and Readability agents - to turn clinical reports into patient-friendly explanations while preserving faithfulness.
- The final Readability-after-Verifier pipeline (v8) achieved 83.3% of outputs at ≤8th-grade Flesch–Kincaid level, 99.93% automated factual fidelity, and 0% automated clinically meaningful hallucination rate across 42 MTSamples records. These are saved-run estimates, not human-validated clinical results.
- Following two Google-relevant themes - trustworthy generative AI and equitable access to information.
- System is intended to improve readability without sacrificing source fidelity.
- Designed to support comparison against a single-prompt baseline and ablation studies.

---

## 👩🏽‍💻 Setup and Installation

### 1. Clone the Repository

First, you must clone the repository and move into the directory:

```bash
git clone https://github.com/Break-Through-Tech/Google-2B-faithfulmed-a-multi-agent-system-for-faithful-patient-friendly-medical-explanations.git
cd Google-2B-faithfulmed-a-multi-agent-system-for-faithful-patient-friendly-medical-explanations
```

### 2. Virtual Environment and Dependencies

Use Python 3.11–3.14, then create the virtual environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Configure Gemini API Access

For live Gemini runs, create a key in [Google AI Studio](https://aistudio.google.com/apikey). Recorded interactive-demo runs do not require an API key.


After getting your Gemini API key, run this command:

```bash
cp .env.example .env
```

Once the .env file is created, paste your key into the GOOGLE_API_KEY variable.

### 4. Run Tests, Workbench, and Interactive Demo

#### Tests

Run the offline unit tests without an API key:

```bash
python3 -m unittest discover -s tests -v
```

#### Interactive Demo

The hosted demo (React + FastAPI, streams every agent live, with replay of recorded runs, faithfulness scores, evidence attribution, and flagged passages) lives in `demo/`. See [`demo/README.md`](demo/README.md) to run or deploy it:

```bash
cd demo/web && npm install && npm run build && cd ../..
python -m uvicorn demo.server:app --port 8000
```

To launch the Streamlit evaluation demo, with the virtual environment active and .env configured:

```bash
python -m streamlit run agentic_system_demo.py
```

#### Local Agent Workbench

After installing requirements in an activated virtual environment, start the local Streamlit workbench:

```bash
python -m streamlit run workbench.py
```

The Streamlit workbench provides separate views for the Baseline, Verifier, Refiner, and Readability agents, selected from the sidebar. The Baseline view reports evaluation metrics; the Verifier view evaluates MedAESQA answers against human labels after generation; and the Refiner and Readability views support agent-specific testing.

## Complete Agent-System Demo

The full-system Streamlit demo is separate from the individual-agent evaluation workbench. It accepts a pasted report or selected examples from the scratch, dev, and test MTSamples/PLABA splits, and provides both the earlier v7 flow and the final v8 Readability-after-Verifier flow. The final flow is Extractor → optional Python UMLS lookup → Simplifier → Verifier/Refiner loop → Readability. One separate factual evaluator checks patient-specific claims against the report and general term explanations against matching UMLS definitions. The page streams ADK model events and offers stage traces as JSON downloads.

From the repository root, with the virtual environment activated and `GOOGLE_API_KEY` saved in `.env`, run:

```bash
python -m streamlit run agentic_system_demo.py
```

Use the top workspace switch to open **Single-agent baseline**. That view loads saved generations and readability metrics from `runs/baseline.jsonl`. **Open cached outputs** is cache-only and makes no API calls. **Evaluate cached baseline outputs** keeps those saved answers and calls only the independent factual evaluator for outputs missing a compatible assessment; it does not regenerate answers or calculate embeddings. **Force new run** asks the baseline Gemini agent for a new simplification, recalculates readability, embeds the new answer, and reruns the factual evaluator; unchanged original-report sentence vectors are reused from the shared cache. Run snapshots are appended to `eval_results/baseline_demo_runs.jsonl`, human claim decisions are appended separately to `eval_results/baseline_claim_reviews.jsonl`, and vectors share the full system's `eval_results/source_embeddings.sqlite3` cache. This gives the baseline the same fidelity, hallucination, source-match, per-example, automatic-claim, and human-review views as the full agentic system. See [the baseline factuality audit](docs/BASELINE_FACTUAL_AUDIT.md) for the saved 42-output review and metric limitations.

The final pipeline is **v8, Readability after the Verifier/Refiner loop**. In Streamlit, select **Readability post-verifier** to open the 42-record MTSamples results used below; this workspace reuses saved Extractor/Simplifier outputs. The **Full agentic system** and **Readability pre-verifier** workspaces retain v7 for comparison. The interactive demo uses v8 for both recorded and fresh live runs.

The production loop permits at most two Verifier-to-Refiner revision cycles. Once the Verifier accepts a draft, Readability edits it, and the independent factual evaluator scores the final text. The final Readability output is not passed back through the production Verifier. If the second revision is still rejected, the latest draft remains available for inspection, but no accepted final explanation is returned.

Choose MTSamples, PLABA, or both; choose `scratch`, `dev`, or `test`; and select only the examples you want to run. For de-identified dataset examples, **Run selected examples** reuses an append-only cached record when its identity, content, models, prompts, and implementation settings match, or when an explicitly reviewed v7 prompt-compatibility rule permits reuse. **Force new run** bypasses the cache and appends a new uniquely identified record without deleting prior runs or inheriting their manual labels. The shared system, pipeline-order, and baseline caches are tracked under `eval_results/`; generated embeddings and other local artifacts are ignored. Open **Saved run history** to restore an older result and continue its review. Pasted reports are kept only in Streamlit session state unless you explicitly download their JSON trace.

In **Human claim review**, every factual-evaluator claim labeled `unsupported` or `contradicted` and `clinically_meaningful: true` is shown with its exact saved claim text, source spans, and evaluator reason. It defaults to **Hallucination**, matching Gemini's evaluator verdict, until you select **Hallucination**, **Not hallucination**, or **Ignore**. Decisions are appended separately to `eval_results/system_claim_reviews.jsonl` under the immutable `run_id` and `claim_id`, so widget reruns, browser refreshes, cached runs, and history reopening preserve them without another model call. Ignored claims are excluded from claim-level calculations. The adjusted rates remain provisional whenever Gemini-default decisions have not been human-reviewed.

The automatic metrics panel remains separate and reports Flesch–Kincaid grade, SMOG, word count, refusal rate, the existing Dale–Chall difficult-word proxy (clearly labeled as a jargon-density proxy), and independent automated estimates of evidence-grounded fidelity and clinically meaningful hallucination rate. Patient-specific claims require report evidence; only general term explanations may use matching UMLS definitions. Readability is computed from the exact final displayed explanation, including bullet punctuation. The refusal detector is a phrase-based heuristic. Automated factual and screening labels are not human-reviewed gold labels, so challenge factuality targets are not declared met from screening alone. MTSamples adjudicated facts and PLABA adaptations are post-generation references only; they are never supplied to the generation pipeline. PLABA screening uses exact professional-source sentence IDs rather than assuming MTSamples-style fact annotations, and the plain-language adaptation is not treated as required wording.

Both demos share `eval_results/system_demo_runs.jsonl`, which stores each run once and retains v8 runs plus the v7 runs used for comparison. Retired v2/v5/v6 runs are preserved in [`eval_results/archive/system_demo_runs.v2-v5-v6.jsonl`](eval_results/archive/system_demo_runs.v2-v5-v6.jsonl), and older prediction, chart, and workbench outputs are preserved in the [early-experiment archive](eval_results/archive/early-experiments/README.md). The interactive demo selects v8 records from the shared cache and compares them with `eval_results/baseline_demo_runs.jsonl`. Archives are separate from the demos' active caches; other local backups in `eval_results/archive/` remain ignored.

### Post-run source similarities

After generation completes (including the final Readability edit in v8), the Streamlit demo embeds each original-report sentence and each final-explanation sentence with `gemini-embedding-001`, `task_type="SEMANTIC_SIMILARITY"`, and the dimensionality in [`config/source_matching.json`](config/source_matching.json). Cosine similarity is calculated locally. Hover or focus an explanation sentence to see its closest original sentence and any additional sentences above the current **Source match threshold**. A similarity match is only a navigation aid: it is not proof of factual support, a support probability, or a faithfulness percentage. Compound explanation sentences may contain claims that the closest sentence does not support.

The provisional default threshold is `0.70`. Moving the slider only filters and relabels already-computed scores; it does not call the API. The threshold is excluded from embedding-cache keys, while the text hash, model, task type, and dimensionality are included. Source and explanation vectors are stored locally in `eval_results/source_embeddings.sqlite3`. The **Source similarities** tab shows whether vectors were newly embedded or loaded from cache, provides a compact cache debug table, and exports the cache as JSONL. Use **Clear embedding cache** in the sidebar to remove all stored vectors. The SQLite cache and downloaded cache exports are Git-ignored and contain no API keys.

The collapsible **Embedding source-match summary** reports the percentage of explanation sentences above and below the selected threshold, the rate with multiple above-threshold candidates, the rate whose top two above-threshold candidates are within `0.05`, and the minimum closest-match score. These values recalculate locally when the slider changes. They are sentence-level similarity diagnostics, not claim-support, factuality, or hallucination scores.

---

## 🏗️ **Project Overview**

Nearly 9 in 10 adults struggle to understand and use health information when it contains unfamiliar or complex terms. This means that people may be unaware of their medical conditions or overall health due to this health literacy gap. This can make it harder for individuals to seek medical help/guidance.

Thus, FaithfulMed aligns with the goal of building a trustworthy clinical explanation system for patient-friendly communication. It sits at the intersection of two Google-relevant themes — trustworthy generative AI and equitable access to information. This means that our core challenge is not only readability, but also source fidelity: the final explanation must remain faithful to the original clinical source rather than sounding plausible but unsupported.

The project uses clinical text and a multi-agent LLM workflow to produce explanations that are both easy to read and faithful to the source. The main research question is whether specialized agents produce better explanations than a single well-prompted model, and which agents matter for each goal.

---

## 📊 **Data Exploration**

The datasets used by this project are MedAESQA, MTSamples, and PLABA. See [`data/`](data/README.md) for the local dataset layout.

### Primary evaluation data
- MedAESQA is the primary evaluation backbone.
- It contains 40 health questions, with human accuracy and evidence-support judgments, and 7,651 evidence excerpts.
- It is intended for Verifier calibration and faithfulness evaluation, not for training.

### Source corpora used for simplification
- MTSamples: de-identified transcribed medical reports used as source documents to simplify.
    - 42 MTSamples reports split across dev, scratch, and test sets.
    - Individually annotated and adjudicated between pairs.
- PLABA: professional-to-plain-language pairs intended as a gold-style simplification resource.
    - 28 samples were selected. Two (`PLABA_TEST_11` and `PLABA_TEST_16`) repeatedly led to model refusals (Extractor recitation failures), so they could not be used. They remain in `data/PLABA/unusable/` for traceability.
    - The usable splits contain 26 samples: 3 scratch, 5 dev, and 18 test. PLABA is not part of the 42-record MTSamples comparison below.

---

## 🧠 **Model Development**

The project is implemented as a multi-agent LLM workflow rather than a single model. The system uses Google's gemini-3.8-flash.

### Agent roles in the current code
- Extractor: identifies clinically meaningful facts and source-grounded medical terms for optional UMLS lookup using the structured schema in `agents/extractor.py`.
- Simplifier: rewrites medical text into patient-friendly language while preserving meaning; its instruction is in `agents/simplifier.py`.
- Verifier: checks whether the explanation is faithful to the original report; its instruction is in `agents/verifier.py`.
- Refiner: makes targeted revisions based on Verifier feedback; its instruction is in `agents/refiner.py`.
- Readability: edits the accepted draft after the Verifier/Refiner loop while preserving clinical meaning; its instruction is in `agents/readability.py`.

### Pipeline structure
The production orchestration is implemented in `agents/production_pipeline.py`.

The flow is:

1. Extractor reads the report once and returns separate `patient_facts` and `lookup_terms` lists.
2. Python validates the selected terms and optionally retrieves provenance-labeled UMLS definitions without another model call.
3. Simplifier turns the source, facts, and available definitions into a patient-friendly draft while treating definitions as general background only.
4. Verifier checks the Simplifier draft and each Refiner revision: patient-specific claims against the report and general term explanations against either explicit source wording or matching UMLS definitions.
5. Refiner makes targeted corrections when required, and every revision returns to the Verifier, up to two revision cycles.
6. After acceptance, Readability makes surface-level edits and is forbidden from adding definitions or medical background.
7. The independent factual evaluator scores the final Readability output against the report and matching UMLS definitions; it does not control the production acceptance loop.

---

## 📈 **Results & Key Findings**

The comparison uses the final **v8 Readability-after-Verifier** pipeline and the single-prompt baseline on the same 42 MTSamples records: 4 scratch, 8 dev, and 30 test. It is not a test-only evaluation. Metrics were recomputed offline on December 11, 2026, from the latest completed v8 record per example in `eval_results/system_demo_runs.jsonl` and the compatible baseline records loaded by `evals/baseline_system.py`. Saved evaluator outputs were reparsed with the current validator; no new model calls were made.

The v8 cache also contains two earlier attempts that the Verifier did not accept. Those attempts are preserved but excluded from this final-output comparison; the rates below describe the selected completed outputs, not success rates across all attempts.

| Metric | Single-agent baseline | Multi-agent v8 |
| --- | ---: | ---: |
| Outputs at ≤8th-grade FK level | 11.9% (5/42) | 83.3% (35/42) |
| Mean Flesch–Kincaid grade | 9.84 | 6.92 |
| Automated factual fidelity | 95.64% (724/757 claims) | 99.93% (1,511/1,512 claims) |
| Outputs with a clinically meaningful hallucination | 24.39% (10/41) | 0% (0/42) |
| Refusal rate | 2.38% (1/42) | 0% (0/42) |

Fidelity is the proportion of validated claims labeled supported by the automated evaluator. The v8 output has one unsupported claim labeled not clinically meaningful, which explains why fidelity is below 100% while the clinically meaningful hallucination rate is 0%. The baseline refusal has no factual claims and is excluded from its 41-output factuality denominator. Both sets have 100% returned-claim validation coverage with the current parser.

These are automated, provisional estimates, not clinician-validated gold scores or population guarantees. Human annotations supply source references, but the reported fidelity numerator comes from the model evaluator. The generator and evaluator use `gemini-3.8-flash`, so shared model bias remains a limitation. See [the baseline factuality audit](docs/BASELINE_FACTUAL_AUDIT.md) for the current calculation and the separately labeled historical audit.

---

## 🚀 **Next Steps**

Since we were unable to implement most of the Stretch Goals, our next steps would be to implement them. Some of those Stretch Goals include:

- Human Evaluation: Patients explain key findings in their own words and clinicians assess faithfulness, missing information, and safety.
- Multilingual extension: adding Spanish generation with a parallel Verifier.
- Personalization layer: adjustable target reading level and tone through the Readability agent.
- Agent-debate variant: replacing the single Verifier agent with two-agent debate.
- Bias and fairness audit: running a structured audit to figure out if the pipeline performs worse on reports involving non-English names, rare conditions, or specific demographic markers.
- Multimodal clinical data integration: using Gemini's native multimodality to process visual medical assets, such as radiology images, alongside textual records for joint explanations.

---

## 📝 **License**

The project code is licensed under the [Apache 2.0 License](LICENSE). Third-party datasets retain their own terms; see the dataset documentation and sources below.

---

## 📄 **Dataset References**

1. Gupta, D., Bartels, D., & Demner-Fushman, D. (2025). A dataset of medical questions paired with automatically generated answers and evidence-supported references. *Scientific Data, 12*, 1035. [Paper](https://doi.org/10.1038/s41597-025-05233-z) · [MedAESQA dataset](https://osf.io/ydbzq/) · [Code](https://github.com/deepaknlp/MedAESQA).

2. Attal, K., Ondov, B., & Demner-Fushman, D. (2023). A dataset for plain language adaptation of biomedical abstracts. *Scientific Data, 10*, 8. [Paper](https://doi.org/10.1038/s41597-022-01920-3) · [PLABA dataset](https://osf.io/rnpmf/).

3. MTSamples. (n.d.). [*Medical transcription sample reports & examples*](https://www.mtsamples.com/).

---

## 🙏 **Acknowledgements**

We are deeply grateful to our Challenge Advisor, Sarita, for her continued guidance and encouragement throughout the project. Her thoughtful answers to our endless questions helped us build a strong foundation and better understand the work ahead. By sharing her personal perspective on the importance of understanding one's medical reports and health history, she inspired us to approach this project with care and dedication.

We're also grateful to our Coach, Rohil, for his support and thoughtful check-ins throughout the project. His encouragement helped us stay grounded, work through challenges, and keep moving forward as a team. He also encouraged open communication, helping us stay connected and aligned as a team.

We appreciate the time and care Sarita and Rohil invested in supporting our progress. We couldn't have done it without them!

---
