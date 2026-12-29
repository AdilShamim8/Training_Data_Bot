"""Configurable cleaning policy and the pipeline cleaning stage.

Every rejection carries the *measured* evidence that triggered it — thresholds
are policy, but the measurements are facts. Language filtering is opt-in
(``allowed_languages=None`` by default) so minority-language documents are
never silently deleted by a default policy.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from ..core.pipeline import PipelineContext, PipelineDocument, PipelineStage, RemovalEntry, StageResult
from ..core.provenance import compute_content_hash
from .language import identify_language
from .normalize import clean_text
from .quality_signals import document_signals
from .tokens import length_profile


@dataclass
class CleaningPolicy:
    """Thresholds and switches for the cleaning stage."""

    # length bounds (document level)
    min_chars: int = 50
    max_chars: int = 2_000_000
    min_words: int = 5
    # normalization
    unicode_form: str = "NFKC"
    fix_mojibake: bool = True
    keep_zero_width_joiners: bool = True  # Bengali/Devanagari conjuncts depend on ZWJ/ZWNJ
    # signal thresholds
    max_line_repetition: float = 0.40
    max_ngram_repetition: float = 0.60
    max_char_run_ratio: float = 0.20
    max_replacement_char_ratio: float = 0.005
    max_control_char_ratio: float = 0.01
    # language handling
    identify_language: bool = True
    allowed_languages: Optional[Set[str]] = None  # None: keep all languages (default)
    # provenance
    allowed_licenses: Optional[Set[str]] = None  # None: no license gate at cleaning time


class CleanStage(PipelineStage):
    name = "clean"
    input_kind = "documents"
    output_kind = "documents"

    def __init__(self, policy: Optional[CleaningPolicy] = None):
        self.policy = policy or CleaningPolicy()

    def _evaluate(self, text: str, signals: Dict[str, float], profile: Dict[str, int], language: Dict[str, Any], document: PipelineDocument) -> List[tuple]:
        policy = self.policy
        reasons: List[tuple] = []

        if profile["chars"] < policy.min_chars:
            reasons.append(("too_short", f"{profile['chars']} chars < min {policy.min_chars}"))
        if profile["chars"] > policy.max_chars:
            reasons.append(("too_long", f"{profile['chars']} chars > max {policy.max_chars}"))
        if profile["words"] < policy.min_words:
            reasons.append(("too_few_words", f"{profile['words']} words < min {policy.min_words}"))
        if signals["line_repetition"] > policy.max_line_repetition:
            reasons.append(("repetitive_lines", f"line repetition {signals['line_repetition']} > {policy.max_line_repetition}"))
        if signals["ngram_repetition"] > policy.max_ngram_repetition:
            reasons.append(("repetitive_ngrams", f"n-gram repetition {signals['ngram_repetition']} > {policy.max_ngram_repetition}"))
        if signals["char_run_ratio"] > policy.max_char_run_ratio:
            reasons.append(("degenerate_run", f"char run ratio {signals['char_run_ratio']} > {policy.max_char_run_ratio}"))
        if signals["replacement_char_ratio"] > policy.max_replacement_char_ratio:
            reasons.append(("corrupted_encoding", f"U+FFFD ratio {signals['replacement_char_ratio']} > {policy.max_replacement_char_ratio}"))
        if signals["control_char_ratio"] > policy.max_control_char_ratio:
            reasons.append(("control_heavy", f"control-char ratio {signals['control_char_ratio']} > {policy.max_control_char_ratio}"))
        if policy.allowed_languages is not None and language.get("language") not in policy.allowed_languages:
            reasons.append(
                (
                    "language_filtered",
                    f"language '{language.get('language')}' not in allowed set {sorted(policy.allowed_languages)}",
                )
            )
        if policy.allowed_licenses is not None:
            license_value = document.provenance.license
            if license_value not in policy.allowed_licenses:
                reasons.append(
                    (
                        "license_filtered",
                        f"license '{license_value}' not in allowed set {sorted(policy.allowed_licenses)}",
                    )
                )
        return reasons

    def run(self, items: List[PipelineDocument], context: PipelineContext) -> StageResult:
        kept: List[PipelineDocument] = []
        removed: List[RemovalEntry] = []
        policy = self.policy

        for document in items:
            cleaning = clean_text(
                document.content,
                unicode_form=policy.unicode_form,
                fix_mojibake=policy.fix_mojibake,
                keep_zero_width_joiners=policy.keep_zero_width_joiners,
            )
            text = cleaning["text"]
            signals = document_signals(text)
            profile = length_profile(text)
            language = identify_language(text) if policy.identify_language else {"language": document.provenance.language or "unknown"}

            reasons = self._evaluate(text, signals, profile, language, document)
            evidence = {
                "signals": signals,
                "length": profile,
                "language": language,
                "applied_cleaning": cleaning["applied"],
            }

            if reasons:
                primary, detail = reasons[0]
                removed.append(
                    RemovalEntry(
                        item_id=document.item_key,
                        stage=self.name,
                        reason=primary,
                        detail=f"{detail}; also triggered: {[r for r, _ in reasons[1:]]}" if len(reasons) > 1 else detail,
                        evidence=evidence,
                    )
                )
                continue

            document.provenance.add_processing_step(
                "clean",
                {"unicode_form": policy.unicode_form, "operations": cleaning["applied"]},
                outputs=1,
            )
            document.provenance.language = str(language.get("language", ""))
            metadata = dict(document.metadata)
            metadata["cleaning"] = evidence
            metadata["cleaned_hash"] = compute_content_hash(text)
            kept.append(PipelineDocument(content=text, provenance=document.provenance, metadata=metadata))

        stats = {
            "kept": len(kept),
            "removed": len(removed),
            "languages": {},
        }
        for document in kept:
            lang = str(document.metadata.get("language", {}).get("language", "unknown")) if isinstance(document.metadata.get("language"), dict) else "unknown"
            stats["languages"][lang] = stats["languages"].get(lang, 0) + 1
        return StageResult(stage=self.name, kept=kept, removed=removed, stats=stats)
