# Contributing

Thanks for considering a contribution. This project has a few non-standard
but strict rules — they exist because the repository's value is that its
claims are trustworthy.

## Ground rules

1. **Never fabricate a metric, a result or a review.** If something is not
   measured, it is not reported. If an experiment fails or produces an
   uncomfortable result, record the result — negative results are results.
2. **No silent drops.** Anything the pipeline removes must land in the
   removal ledger with a reason code and measured evidence.
3. **Deterministic by default.** New pipeline behavior must be seed-stable
   and offline-testable. Randomized hashing (Python `hash()`) must never
   touch reproducible outputs — use the keyed hashing in
   `deduplication/minhash.py`.
4. **Honest labels.** A score carries its basis (`deterministic` / `model` /
   `human`); synthetic data is labeled synthetic; author annotations say
   author. An unmeasured dimension is omitted, not faked.
5. **Preserve the legacy API.** `TrainingDataBot`'s async methods and the
   loader/exporter contracts must keep working; breakage needs a deprecation
   cycle and a migration note.

## Development setup

```bash
git clone https://github.com/AdilShamim8/Training_Data_Bot.git
cd Training_Data_Bot
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m pytest tests/
```

The full suite must pass before any push. Also run the offline end-to-end:

```bash
training-data-bot quickstart --out-dir runs/smoke
```

## Making changes

- **Small, coherent commits** with conventional messages
  (`feat(scope): …`, `fix(scope): …`, `test(scope): …`, `docs(scope): …`,
  `research(scope): …`). A commit is one reviewable improvement; never
  split one improvement into fragments and never mix unrelated changes.
- **Every new module ships with tests** in the same change. Bug fixes ship
  with the regression test that would have caught them.
- **Experiments** must go through `experiments/framework.py` — the framework
  refuses to record a result missing its question, hypothesis or
  measurements, and writes the source commit and reproduction command.
- **Fixtures only from `datasets/synthetic/`.** Tests never use personal
  data, scraped content, or third-party copyrighted text. Synthetic PII in
  tests uses the established fake patterns (example-fixture.com, the
  standard test card number).
- **Studio changes** must keep the page local-first: no network primitives
  (`fetch`/XHR/WebSocket/sendBeacon) — a test enforces this — and must pass
  `node --check`.

## Adding a pipeline stage

1. Subclass `PipelineStage` (`core/pipeline.py`), set `name`, `input_kind`,
   `output_kind`.
2. Implement `run(items, context) -> StageResult` — removals go through
   `self.reject(...)` with reason codes and measured evidence.
3. Add unit tests proving the ledger entries, then an integration test
   composing your stage into a `PipelineRunner` chain.
4. Document the stage in `docs/architecture.md`'s stage inventory.

## Reporting issues

Bugs: open an issue with the command/code path, expected vs actual, and the
commit you ran on. Security: see [SECURITY.md](SECURITY.md) — do not open
public PRs exposing live vulnerabilities.

## License

Contributions are accepted under the repository's MIT license. Note that
this licenses **code**; any dataset you generate from your own documents
inherits your documents' licenses, not this one.
