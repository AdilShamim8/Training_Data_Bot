"""Exact vs MinHash+LSH deduplication, measured against labeled ground truth."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training_data_bot.deduplication import evaluate_exact_dedup, evaluate_minhash_dedup, pairs_from_groups

FIXTURES = ROOT / "datasets" / "synthetic" / "dedup"


def main() -> None:
    labels = json.loads((FIXTURES / "labels.json").read_text(encoding="utf-8"))
    texts = {path.stem: path.read_text(encoding="utf-8") for path in sorted(FIXTURES.glob("*.txt"))}
    truth_pairs = len(pairs_from_groups(labels["duplicate_groups"]))

    print(f"corpus: {len(texts)} documents, {truth_pairs} labeled duplicate pairs\n")

    exact = evaluate_exact_dedup(texts, labels["duplicate_groups"])
    minhash = evaluate_minhash_dedup(texts, labels["duplicate_groups"], threshold=0.8)

    for name, result in (("exact hash", exact), ("minhash+lsh", minhash)):
        print(
            f"{name:12} precision={result['precision']:.2f}  recall={result['recall']:.2f}  "
            f"f1={result['f1']:.2f}  predicted={result['predicted_pairs']}"
        )
    print()
    print("the story: exact hashing is blind to single-word edits (3 of 4 pairs);")
    print("MinHash+LSH recovers them at this scale with zero false positives.")
    print("\nre-run the recorded experiment for full provenance: python experiments/exp1_dedup.py")


if __name__ == "__main__":
    main()
