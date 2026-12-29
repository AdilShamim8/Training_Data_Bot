"""Experiment 7 — dataset curation vs downstream model performance.

The mission's question: does data curation change what a model learns?
Arms (controlled synthetic corpus, CPU, no external models):

1. unfiltered — with injected duplicate documents and degenerate
   single-sentence-repeat documents;
2. deduplicated — exact duplicates removed;
3. deduplicated + quality-filtered — degenerate documents also removed.

Each arm trains a bigram language model **from scratch** (add-k smoothing,
implemented below) and evaluates perplexity on a held-out sentence set that
is disjoint from the training pool. Honest scope: an n-gram model is a real
trained model but a toy one — this measures the curation→behavior link at
demonstration scale, NOT LLM-scale dedup effects (see Lee et al. 2022 for
those).
"""
from __future__ import annotations

import math
import random
from collections import Counter

from framework import record_result

SENTENCE_POOL = [
    "the pipeline ingests documents from configured sources",
    "cleaning normalizes unicode and collapses whitespace runs",
    "deduplication removes exact copies and near duplicates",
    "quality scoring measures every record on transparent dimensions",
    "source groups never span the training and test splits",
    "provenance records where each document came from",
    "licenses govern what the dataset content may be used for",
    "the exporter validates every record before writing it",
    "generation is deterministic and runs fully offline",
    "evidence quotes tie each answer to its source sentence",
    "the audit log chains hashes across every processing decision",
    "review status is stated rather than implied",
    "retention policies decide how long sources are kept",
    "deletion removes a source together with its derived records",
    "split proportions follow largest remainder allocation",
    "language identification reports scripts rather than guessing",
    "the removal ledger carries the reason for every rejection",
    "dataset manifests record the exact reproduction steps",
    "privacy scanning flags emails cards and secret tokens",
    "redaction operators replace mask or hash the flagged spans",
]

EVAL_SENTENCES = [
    "the pipeline validates records before export",
    "evidence quotes support every generated answer",
    "deduplication improves evaluation integrity",
    "provenance makes the dataset auditable",
    "quality dimensions report their own limitations",
    "cleaning removes corrupted and repetitive documents",
    "licenses constrain the uses of the content",
    "the manifest records the split methodology",
    "splits keep whole documents together",
    "the ledger explains every removal decision",
]

SEED = 0


def build_documents():
    rng = random.Random(SEED)
    pool = list(SENTENCE_POOL)
    documents = []
    for _ in range(40):
        documents.append(". ".join(rng.sample(pool, 5)) + ".")
    # contamination: 16 exact duplicate documents
    duplicates = [documents[i] for i in rng.sample(range(40), 16)]
    # contamination: 6 degenerate documents (one sentence repeated)
    degenerate = [". ".join([pool[i]] * 5) + "." for i in rng.sample(range(len(pool)), 6)]
    return documents + duplicates + degenerate


def deduplicate(documents):
    seen = set()
    kept = []
    for document in documents:
        if document not in seen:
            seen.add(document)
            kept.append(document)
    return kept


def quality_filter(documents):
    kept = []
    for document in documents:
        lines = [line.strip() for line in document.split(".") if line.strip()]
        if not lines:
            continue
        repetition = 1 - len(set(lines)) / len(lines)
        if repetition <= 0.4:
            kept.append(document)
    return kept


def tokenize(text):
    return [token for token in text.replace(".", "").split() if token]


class BigramLM:
    """Add-k smoothed bigram model trained from scratch."""

    def __init__(self, smoothing=0.01):
        self.smoothing = smoothing
        self.unigrams: Counter = Counter()
        self.bigrams: Counter = Counter()

    def train(self, texts):
        for text in texts:
            tokens = ["<s>"] + tokenize(text) + ["</s>"]
            self.unigrams.update(tokens)
            self.bigrams.update(zip(tokens, tokens[1:]))

    def perplexity(self, texts):
        log_prob = 0.0
        token_count = 0
        vocabulary = len(self.unigrams)
        for text in texts:
            tokens = ["<s>"] + tokenize(text) + ["</s>"]
            for prev, current in zip(tokens, tokens[1:]):
                probability = (self.bigrams[(prev, current)] + self.smoothing) / (
                    self.unigrams[prev] + self.smoothing * vocabulary
                )
                log_prob += math.log2(probability)
                token_count += 1
        return round(2 ** (-log_prob / token_count), 3) if token_count else float("inf")


def run():
    unfiltered = build_documents()
    deduplicated = deduplicate(unfiltered)
    filtered = quality_filter(deduplicated)

    arms = {}
    for name, corpus in (("unfiltered", unfiltered), ("deduplicated", deduplicated), ("deduplicated_quality_filtered", filtered)):
        model = BigramLM()
        model.train(corpus)
        arms[name] = {
            "training_documents": len(corpus),
            "training_tokens": sum(model.unigrams.values()),
            "heldout_perplexity": model.perplexity(EVAL_SENTENCES),
        }

    return {
        "research_question": "Does removing duplicates and degenerate documents change the held-out perplexity of a model trained on the corpus?",
        "hypothesis": "Duplicate- and repetition-heavy training data concentrates probability mass on repeated patterns, so the curated arms achieve lower perplexity on a clean, diverse held-out set.",
        "baseline": "unfiltered arm (duplicates + degenerate documents included)",
        "sample": {
            "pool_sentences": len(SENTENCE_POOL),
            "eval_sentences": len(EVAL_SENTENCES),
            "unfiltered_documents": len(unfiltered),
        },
        "seed": SEED,
        "config": {"model": "add-k smoothed bigram, trained from scratch", "smoothing_k": 0.01, "documents_per_arm": {name: arm["training_documents"] for name, arm in arms.items()}},
        "measurements": arms,
        "findings": "perplexity deltas between arms are the measured result; check measurements.heldout_perplexity across arms",
        "failure_cases": "n-gram models cannot capture syntax or long-range structure; effects here are distributional only",
        "limitations": "Toy-scale demonstration on a controlled synthetic corpus with a from-scratch bigram model: this tests that curation changes downstream model behavior, NOT that dedup improves LLMs. Corpus-scale evidence for the latter is Lee et al. 2022 (see docs/research-notes.md).",
    }


if __name__ == "__main__":
    record_result("exp7_quality_vs_model", run, "python experiments/exp7_quality_vs_model.py")
