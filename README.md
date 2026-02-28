[# Training Data Bot

Enterprise-grade training data curation bot for building LLM fine-tuning datasets from files and web sources.

This project follows the architecture from **Production AI Tutorial.pdf** (Steps 1-5):
- Package entry point (`training_data_bot/__init__.py`)
- Main orchestrator (`TrainingDataBot`)
- Core data models (`models.py`)
- Unified document loading pipeline (`UnifiedLoader`)
- Specialized loaders (`DocumentLoader`, `PDFLoader`, `WebLoader`)

## Project Purpose

`TrainingDataBot` provides one high-level workflow:
1. Load documents from mixed sources (file paths, folders, URLs)
2. Chunk and process content into training examples
3. Evaluate dataset quality
4. Export dataset in standard formats

## Simple Summary Comment (From the PDF)

"If you’re new to this project, think of it like a smart factory: one main manager (`TrainingDataBot`) accepts documents from many places, sends each document to the right specialist loader (PDF, text, or web), breaks the text into smaller chunks, creates training examples, checks quality, and exports a clean dataset. The big idea in the tutorial is to hide complexity behind one easy interface, so users can run the full pipeline without knowing the internal details."

## Installation

### 1) Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2) Install dependencies

```powershell
pip install -r requirements.txt
```

## Quick Start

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
            task_types=None,  # defaults to QA, classification, summarization
            quality_filter=True,
        )

        report = await bot.evaluate_dataset(dataset)
        print(report.overall_score, report.passed)

        await bot.export_dataset(
            dataset=dataset,
            output_path="output/training_data.jsonl",
            format="jsonl",
            split_data=True,
        )

        print(bot.get_statistics())

asyncio.run(main())
```

## How It Works

### 1) Loading (`sources/`)
- `UnifiedLoader` auto-detects source type and routes to:
  - `PDFLoader` for PDF
  - `DocumentLoader` for TXT/MD/HTML/JSON/CSV/DOCX
  - `WebLoader` for HTTP/HTTPS URLs
- Supports directory loading with parallel execution.

### 2) Preprocessing (`preprocessing/`)
- `TextPreprocessor.chunk_document()` splits each document into `TextChunk` entries using chunk size + overlap.

### 3) Task Generation (`tasks/`)
- `TaskManager` applies task generators per chunk:
  - `QAGenerator`
  - `ClassificationGenerator`
  - `SummarizationGenerator`
- Produces candidate training example content (`input_text`, `output_text`).

### 4) Quality Evaluation (`evaluation/`)
- `QualityEvaluator` scores examples and datasets using tutorial-aligned metrics:
  - `toxicity`, `bias`, `diversity`, `coherence`, `relevance`
- Returns a `QualityReport` with pass/fail + warnings/issues.

### 5) Export (`storage/`)
- `DatasetExporter` supports: `jsonl`, `json`, `csv`
- Optional split export (`train`, `validation`, `test`) for `jsonl`.

## Public API

Import directly from package root:

```python
from training_data_bot import (
    TrainingDataBot,
    settings,
    UnifiedLoader,
    QAGenerator,
    DatasetExporter,
)
```

## Fixes and Enhancements Made

During review against the tutorial, the following issues were identified and corrected:

1. **Critical orchestration stubs fixed**
   - Implemented `TrainingDataBot.process_documents()`
   - Implemented `TrainingDataBot.evaluate_dataset()`
   - Implemented `TrainingDataBot.export_dataset()`
   - Added robust internal statistics helpers used by `get_statistics()`

2. **Missing processing pipeline implemented**
   - Implemented text chunking in `TextPreprocessor`
   - Implemented task generators and task manager execution flow
   - Implemented dataset quality scoring/reporting
   - Implemented exporter logic for JSONL/JSON/CSV + optional splitting

3. **Broken package exports fixed**
   - Added missing subpackage `__init__.py` files for:
     - `core`, `sources`, `tasks`, `preprocessing`, `evaluation`, `storage`, `ai`, `decodo`
   - Ensures root-level imports in `training_data_bot/__init__.py` resolve correctly.

4. **Runtime validation completed**
   - Executed a smoke test covering: load → process → evaluate → export
   - Verified successful end-to-end run and clean teardown.

## Notes

- This implementation is intentionally lightweight and deterministic in generation/evaluation so the full tutorial workflow is runnable out of the box.
- You can extend generators and quality scoring with model-based logic (`AIClient`) as a next step.

## Verification: Added Details You Were Right About

After re-checking the PDF tutorial structure, these important points are now explicitly covered in this README:

- The tutorial scope here is **Steps 1-5 only** (the provided PDF ends at page 52, Step 5 conclusion).
- `__init__.py` is the package “front desk” that exposes the public API.
- `TrainingDataBot` is the orchestrator with lifecycle flow (load → process → evaluate → export → cleanup).
- The document highway design includes auto-detection, specialist routing, parallel loading, and error handling.
- Core data model families are part of the intended architecture (documents, tasks, training examples, quality reports, jobs).

Implementation note: advanced model-driven generation is still intentionally simplified in this codebase (deterministic generators), which keeps the tutorial workflow runnable while leaving room to plug in `AIClient` later.

## License

See `LICENSE`.](https://github.com/AdilShamim8/Training_Data_Bot)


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
