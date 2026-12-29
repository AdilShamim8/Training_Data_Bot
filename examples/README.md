# Examples

Small, runnable scripts for the main workflows. Run them from the repository
root with the package installed (`pip install -e .`).

| Example | What it shows | Run |
|:---|:---|:---|
| `example_quickstart.py` | the full pipeline in one call, with the artifact set explained | `python examples/example_quickstart.py` |
| `example_dedup.py` | exact vs MinHash dedup on the labeled fixture corpus, with measured precision/recall | `python examples/example_dedup.py` |
| `example_leakage.py` | random vs group-aware splitting, audited both ways | `python examples/example_leakage.py` |
| `example_privacy.py` | PII detection, redaction operators, sensitivity gating and the audit log | `python examples/example_privacy.py` |
| `example_providers.py` | provider configuration contract (runs fully offline; explains the env vars) | `python examples/example_providers.py` |
| `example_governance.py` | manifests, versioning, dataset cards and the export approval gate | `python examples/example_governance.py` |

All examples use only the repository's synthetic fixture corpora — no
personal data, no third-party content, no network access, no API keys.
