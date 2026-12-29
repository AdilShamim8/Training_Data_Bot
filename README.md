# Training Data Bot

Turn raw documents into clean, provenance-tracked, training-ready datasets for LLM fine-tuning — deterministic and offline by default, with optional model providers for real generation.

The pipeline: **ingest → clean → deduplicate → generate → evaluate → split → export**, with every removal recorded and every export schema-validated.

```
sources ──▶ ingest ──▶ clean ──▶ dedup (exact + MinHash/LSH) ──▶ generate
                                                                     │
  dataset card + manifest ◀── export (validated) ◀── split ◀── evaluate (multi-dimensional)
```

## What it does

- **Ingests** PDF, TXT, MD, HTML, CSV, JSON, JSONL, Parquet, DOCX (extra), directories, authorized web pages (SSRF-hardened), and Hugging Face datasets (extra) — every document carries a content hash, license/permission metadata and processing history.
- **Cleans** with script-safe normalization (Bengali ZWJ/ZWNJ preserved), measured repetition/corruption signals, and language identification that reports scripts instead of guessing. Language filtering is opt-in — minority-language documents are never dropped by default.
- **Deduplicates** exactly (content hashes) and approximately (MinHash + LSH with verified clustering); precision/recall measured against a labeled corpus (see `experiments/`).
- **Generates** 13 deterministic, grounded task types: quote-QA, cloze, continuation, entity extraction, classification, extractive summary, code explanation, multi-turn, tool-use (real local tool execution), preference pairs with a stated ordering rule, unanswerable, refusal, error correction. Optional OpenAI-compatible/HF providers enforce budgets, timeouts and typed errors.
- **Evaluates** on nine transparent dimensions (schema validity, completeness, groundedness, instruction compliance, length sanity, linguistic quality, provenance completeness, lexical safety floor, privacy risk) — every score states its basis and limitations. No fabricated metrics.
- **Splits** train/validation/test with whole source groups and near-duplicate clusters kept together (seeded, deterministic), audited for identity/group/n-gram leakage. Temporal and domain-aware strategies included.
- **Exports** validated trainer formats mirroring the TRL contract: language-modeling, prompt-completion, conversational, tool-use, preference (explicit/implicit), unpaired preference, prompt-only — as JSONL/JSON/CSV/Parquet plus a `datasets.load_dataset`-ready layout. Invalid records are never written.
- **Governs** with PII/secret detection (Luhn-validated cards, replace/mask/hash redaction), sensitivity classification with an external-provider boundary, a hash-chained audit log, retention policies, transitive source deletion, content-addressed dataset versions, manifests, Datasheets-mapped dataset cards, and an export approval gate (reviewed, or explicitly recorded override — never silent).
- **Studio**: a local-first static app (`studio/index.html`) with nine views — pipeline builder, dataset explorer, quality dashboard, human review, preference annotation, lineage, split inspector, export manager, research dashboard. Your data files never leave the browser.

## Quickstart (no cost, fully offline)

```bash
pip install -e .
training-data-bot quickstart --out-dir runs/quickstart
```

That single command runs the whole pipeline on the bundled synthetic corpus and writes records, a pipeline report, a quality report, a split audit (asserted clean), validated exports for every family, a `datasets`-ready layout, a manifest, a dataset card and an explicit release-approval record.

The 13-step version, command by command:

```bash
training-data-bot ingest datasets/synthetic/cleaning --out output/documents.jsonl
training-data-bot clean --in-path output/documents.jsonl --out output/cleaned.jsonl
training-data-bot deduplicate --in-path output/cleaned.jsonl --out output/deduped.jsonl
training-data-bot generate --in-path output/deduped.jsonl --out output/records.jsonl
training-data-bot evaluate --in-path output/records.jsonl --report output/quality.json
training-data-bot split --in-path output/records.jsonl --seed 0
training-data-bot export --in-path output/records.jsonl --out-dir output/exports
training-data-bot manifest --in-path output/records.jsonl --out output/manifest.json
training-data-bot verify --in-path output/records.jsonl --manifest output/manifest.json
training-data-bot overlap --in-path output/records.jsonl --reference other_dataset/records.jsonl --out output/overlap.json
training-data-bot apply-review --in-path output/records.jsonl --review-log reviews.jsonl
training-data-bot inspect --in-path output/records.jsonl
```

Six runnable `examples/` scripts walk through the dedup measurement, the
leakage audit, the privacy pipeline, provider configuration (fully offline),
governance and the full quickstart.

## Real model providers (optional)

The core pipeline never calls a model. To use a real provider:

```bash
export TRAINING_DATA_BOT_API_BASE="https://router.huggingface.co/v1"   # or any OpenAI-compatible endpoint
export HUGGING_FACE_HUB_TOKEN="hf_..."                                  # or TRAINING_DATA_BOT_API_KEY
export TRAINING_DATA_BOT_MODEL="meta-llama/Llama-3.1-8B-Instruct"      # required: there is no default model
```

Credentials are never hardcoded or logged; calls are budget-capped (OWASP LLM10), retried only for transient classes, and surface typed errors with status and body. Sensitive documents never leave the local pipeline without explicit authorization.

## Research experiments

Seven executed, reproducible experiments under `experiments/` (results recorded by the runs themselves — see `experiments/README.md` for the measured numbers):

1. Exact vs MinHash+LSH deduplication (precision/recall/memory)
2. Quality filtering: retention, false rejections, defect catch
3. Random vs group-aware splitting: measured cross-split contamination
4. Grounded vs unconstrained generation: degenerate-answer rates
5. Diversity-aware sampling: coverage entropy vs yield trade-off
6. Bengali vs English pipeline symmetry (ZWJ/ZWNJ preservation verified)
7. Curation vs downstream model perplexity (from-scratch bigram, honest toy-scale scope)

## Repository layout

```
training_data_bot/     core, sources, preprocessing, deduplication, generation,
                       evaluation, annotation, governance, lineage, splitting,
                       exporters, cli — plus the legacy async API (preserved)
tests/                 200+ tests (unit, integration, end-to-end CLI, studio)
experiments/           the research laboratory with recorded results
benchmarks/            author-labeled quality benchmark
datasets/synthetic/    original EN+BN fixture corpora with dedup ground truth
studio/                Training Data Studio (static, local-first)
docs/                  recovery report, gap register, research notes
```

## Honest scope

- Deterministic generation and evaluation are heuristics, labeled as such — not model or human judgments.
- The legacy `AIClient`/`DecodoClient` placeholders are preserved for interface compatibility; real providers are the optional path above.
- Experiments are mechanism demonstrations on synthetic corpora, not corpus-scale evidence (the relevant literature is cited in `docs/research-notes.md`).
- Automated redaction reduces risk; it does not guarantee anonymization.

---

## How the project works (pipeline)

The main orchestrator is `TrainingDataBot`. It runs this workflow:

1. **Load documents**
  - `UnifiedLoader` detects input type and routes to:
    - `PDFLoader`
    - `DocumentLoader`
    - `WebLoader`

2. **Preprocess text**
  - `TextPreprocessor` chunks each document into overlapping text segments.

3. **Generate training tasks**
  - `TaskManager` applies task generators:
    - QA generation
    - Classification
    - Summarization

4. **Evaluate quality**
  - `QualityEvaluator` scores dataset quality and returns a `QualityReport`.
  - Optional quality filtering removes weaker examples.

5. **Export dataset**
  - `DatasetExporter` writes output as `jsonl`, `json`, or `csv`.
  - Optional split export for train/validation/test.

---

## How the project works (pipeline)

The main orchestrator is `TrainingDataBot`. It runs this workflow:

1. **Load documents**
  - `UnifiedLoader` detects input type and routes to:
    - `PDFLoader`
    - `DocumentLoader`
    - `WebLoader`

2. **Preprocess text**
  - `TextPreprocessor` chunks each document into overlapping text segments.

3. **Generate training tasks**
  - `TaskManager` applies task generators:
    - QA generation
    - Classification
    - Summarization

4. **Evaluate quality**
  - `QualityEvaluator` scores dataset quality and returns a `QualityReport`.
  - Optional quality filtering removes weaker examples.

5. **Export dataset**
  - `DatasetExporter` writes output as `jsonl`, `json`, or `csv`.
  - Optional split export for train/validation/test.

---

## Project structure (high level)

- `training_data_bot/bot.py` → main orchestrator (`TrainingDataBot`)
- `training_data_bot/sources/` → file/pdf/web loading
- `training_data_bot/preprocessing/` → chunking and text preparation
- `training_data_bot/tasks/` → training example generation
- `training_data_bot/evaluation/` → quality scoring
- `training_data_bot/storage/` → dataset exporting and persistence helpers
- `training_data_bot/models.py` → core data models

---

## Step-by-step: how to run this project

These instructions work on **Windows, macOS, and Linux** with Python 3.9 or newer.

### 1) Open a terminal in the project root

```bash
cd Training_Data_Bot
```

### 2) Create and activate a virtual environment

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, run once, then activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

**macOS / Linux (bash or zsh)**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3) Install the package

```bash
pip install -e .
```

This installs the `training_data_bot` package and its core dependencies
(pydantic, httpx, beautifulsoup4, PyMuPDF). Optional features install as extras:

```bash
pip install -e ".[docx]"     # DOCX source support
pip install -e ".[parquet]"  # Parquet export support
pip install -e ".[dev]"      # test dependencies (pytest, docx, parquet)
```

You can also run `pip install -r requirements.txt` for the full legacy dependency set.

### 4) Run a quick end-to-end example

Create a file named `run_example.py` in the project root and paste:

```python
import asyncio
from training_data_bot import TrainingDataBot


async def main():
   async with TrainingDataBot() as bot:
      documents = await bot.load_documents([
        "docs/manual.pdf",
        "docs/notes.txt",
        "https://example.com/help"
      ])

      dataset = await bot.process_documents(
        documents=documents,
        task_types=None,
        quality_filter=True,
        chunk_size=800,
        overlap=120,
        quality_threshold=0.65,
      )

      report = await bot.evaluate_dataset(dataset)
      print("Quality score:", report.overall_score)
      print("Passed:", report.passed)

      output_path = await bot.export_dataset(
        dataset=dataset,
        output_path="output/training_data.jsonl",
        format="jsonl",
        split_data=True,
      )

      print("Exported to:", output_path)
      print("Stats:", bot.get_statistics())


if __name__ == "__main__":
   asyncio.run(main())
```

Run it:

```bash
python run_example.py
```

### 5) Check output

The exporter writes train/validation/test files under `output/`
(`training_data_train.jsonl`, `training_data_validation.jsonl`,
`training_data_test.jsonl`), and `export_dataset` returns the path of the train
artifact it actually wrote.

---

## Minimal usage API

```python
from training_data_bot import TrainingDataBot
```

Main methods (legacy async API, preserved):

- `load_documents(...)`
- `process_documents(...)`
- `evaluate_dataset(...)`
- `export_dataset(...)`
- `get_statistics()`
- `run_pipeline(sources, out_dir)` — modern one-call surface producing records + full artifact set

---

## Common real-world use cases

1. **Support chatbot training**
  - Convert help-center docs + FAQs into QA training examples.

2. **Internal knowledge assistant**
  - Transform company policies and manuals into structured fine-tuning data.

3. **Domain-specific model improvement**
  - Build a custom dataset from technical documentation in finance, legal, healthcare, etc.

4. **Data curation workflows for ML teams**
  - Standardize document-to-dataset preprocessing in one repeatable pipeline.

---

## Troubleshooting

- **Module import errors**
  - Confirm virtual environment is active before running Python.

- **No output examples generated**
  - Check that source files/URLs are valid and contain enough text.

- **Very few examples after filtering**
  - Lower `quality_threshold` or set `quality_filter=False`.

- **Path/file not found**
  - Use correct absolute/relative paths for your local files.

---

## Notes

- **The AI and Decodo clients are placeholders** (kept for interface compatibility); no model API calls are made out of the box — the optional provider path is above.
- **Deterministic generation and evaluation are heuristics** — labeled as such everywhere, never presented as model or human judgment.
- Capability status — implemented / tested / measured / planned / blocked — is tracked per item in [docs/gap-register.md](docs/gap-register.md); what changed and when is in [CHANGELOG.md](CHANGELOG.md).

---

## License

The code in this repository is released under the MIT license (see
[LICENSE](LICENSE)).

**The MIT license covers the code only.** It does not change the licenses of any
documents you feed into the pipeline, and it does not grant rights to third-party
source content or to datasets you generate from it. You are responsible for having
the right to use your source documents, and for the contents of any dataset you
publish.



```mermaid
graph LR
    %% Main Nodes
    Root["📁 Project Root"]
    
    %% Top-Level Files & Folders
    Root --> D1["📁 Training Data Bot Tutorial"]
    Root --> F1("📄 Architecting_the_Training_Data_Bot.pdf")
    Root --> F2("📄 Production AI Tutorial.pdf")
    Root --> F3("🖼️ Mind Map.png")
    
    %% Main Package
    Root --> Pkg["📁 training_data_bot"]
    
    Pkg --> Pkg_Init("🐍 __init__.py")
    Pkg --> Pkg_Bot("🐍 bot.py")
    
    %% Subpackages
    Pkg --> AI["📁 ai"]
    AI --> AI_Init("🐍 __init__.py")
    AI --> AI_Client("🐍 client.py")
    
    Pkg --> Core["📁 core"]
    Core --> Core_Init("🐍 __init__.py")
    Core --> Core_Config("🐍 config.py")
    Core --> Core_Exc("🐍 exceptions.py")
    Core --> Core_Log("🐍 logging.py")
    
    Pkg --> Decodo["📁 decodo"]
    Decodo --> Dec_Init("🐍 __init__.py")
    Decodo --> Dec_Client("🐍 client.py")
    
    Pkg --> Eval["📁 evaluation"]
    Eval --> Eval_Init("🐍 __init__.py")
    Eval --> Eval_Qual("🐍 quality_evaluator.py")
    
    Pkg --> Preproc["📁 preprocessing"]
    Preproc --> Pre_Init("🐍 __init__.py")
    Preproc --> Pre_Text("🐍 text_preprocessor.py")
    
    Pkg --> Sources["📁 sources"]
    Sources --> Src_Init("🐍 __init__.py")
    Sources --> Src_Base("🐍 base.py")
    Sources --> Src_Doc("🐍 document.py")
    Sources --> Src_PDF("🐍 pdf.py")
    Sources --> Src_Uni("🐍 unified.py")
    Sources --> Src_Web("🐍 web.py")
    
    Pkg --> Storage["📁 storage"]
    Storage --> Sto_Init("🐍 __init__.py")
    Storage --> Sto_DB("🐍 database.py")
    Storage --> Sto_Exp("🐍 exporter.py")
    
    Pkg --> Tasks["📁 tasks"]
    Tasks --> Task_Init("🐍 __init__.py")
    Tasks --> Task_Gen("🐍 generators.py")
    Tasks --> Task_Man("🐍 manager.py")
    
    %% Styling classes for a polished look
    classDef folder fill:#e1f5fe,stroke:#01579b,stroke-width:2px,color:#000;
    classDef file fill:#fff8e1,stroke:#ff8f00,stroke-width:1px,color:#000;
    classDef python fill:#e8f5e9,stroke:#2e7d32,stroke-width:1px,color:#000;
    
    %% Applying styles
    class Root,D1,Pkg,AI,Core,Decodo,Eval,Preproc,Sources,Storage,Tasks folder;
    class F1,F2,F3 file;
    class Pkg_Init,Pkg_Bot,AI_Init,AI_Client,Core_Init,Core_Config,Core_Exc,Core_Log,Dec_Init,Dec_Client,Eval_Init,Eval_Qual,Pre_Init,Pre_Text,Src_Init,Src_Base,Src_Doc,Src_PDF,Src_Uni,Src_Web,Sto_Init,Sto_DB,Sto_Exp,Task_Init,Task_Gen,Task_Man python;
```
