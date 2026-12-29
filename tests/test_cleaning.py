"""Tests for normalization, token counting, language ID, signals and the clean stage."""
from training_data_bot.core.pipeline import PipelineDocument
from training_data_bot.preprocessing import (
    CleanStage,
    CleaningPolicy,
    approx_token_count,
    clean_text,
    document_signals,
    identify_language,
    length_profile,
    mojibake_score,
    repair_mojibake,
    strip_control_characters,
)

BENGALI = (
    "প্রশিক্ষণ ডেটা পাইপলাইন কাঁচা নথি থেকে উচ্চমানের ডেটাসেট তৈরি করে। "
    "এটি নথি লোড করে, পাঠ্য পরিষ্কার করে এবং প্রশিক্ষণের উদাহরণ তৈরি করে। "
    "ডেটার মান যাচাই একটি গুরুত্বপূর্ণ ধাপ।"
)
ENGLISH = (
    "The training data pipeline turns raw documents into high quality datasets. "
    "It loads documents, cleans text, and generates training examples for models."
)


# ------------------------------------------------------------- normalization
def test_unicode_normalization_and_whitespace():
    result = clean_text("Ｆｕｌｌｗｉｄｔｈ   text\t\twith   runs\n\n\n\nof blanks")
    assert "Fullwidth text with runs" in result["text"]
    assert "\n\n\n" not in result["text"]
    assert "whitespace" in result["applied"]


def test_control_characters_stripped_but_newlines_kept():
    cleaned = strip_control_characters("keep\x00this\x01but\nnot\x7fthis")
    assert "\x00" not in cleaned and "\x01" not in cleaned and "\x7f" not in cleaned
    assert "\n" in cleaned
    assert "keepthisbut" in cleaned.replace("\n", "")


def test_zero_width_joiners_preserved_for_indic_scripts():
    bengali_with_zwj = "মো\u200dবাইল এবং জ\u200cন"
    cleaned = strip_control_characters(bengali_with_zwj, keep_zero_width_joiners=True)
    assert "\u200d" in cleaned and "\u200c" in cleaned

    aggressive = strip_control_characters(bengali_with_zwj, keep_zero_width_joiners=False)
    assert "\u200d" not in aggressive  # opt-in only


def test_meaningless_zero_widths_always_dropped():
    cleaned = strip_control_characters("a\u200bb\ufeffc")
    assert "\u200b" not in cleaned and "\ufeff" not in cleaned
    assert cleaned == "abc"


def test_mojibake_repair_only_when_it_actually_helps():
    damaged = "cafÃ© naÃ¯ve rÃ©sumÃ©"
    assert mojibake_score(damaged) > 0
    repaired, applied = repair_mojibake(damaged)
    assert applied and repaired == "café naïve résumé"

    fine = "plain english text with no encoding issues"
    untouched, applied = repair_mojibake(fine)
    assert not applied and untouched == fine


# ------------------------------------------------------------- token counting
def test_token_counting_is_whitespace_plus_punctuation():
    # 4 whitespace words (Hello, | world! | It's | fine.) + 4 punctuation marks (, ! ' .)
    assert approx_token_count("Hello, world! It's fine.") == 8
    profile = length_profile(BENGALI)
    assert profile["words"] > 10  # Bengali uses spaces; words are countable
    assert profile["approx_tokens"] >= profile["words"]
    assert length_profile("")["chars"] == 0


# ------------------------------------------------------------- language id
def test_language_identification_bengali_and_english():
    bn = identify_language(BENGALI)
    assert bn["language"] == "bn" and bn["script"] == "bengali"
    assert bn["confidence"] > 0.9

    en = identify_language(ENGLISH)
    assert en["language"] == "en" and en["script"] == "latin"

    mixed = identify_language(BENGALI + " " + ENGLISH)
    assert mixed["language"] == "mixed"

    assert identify_language("")["language"] == "unknown"
    assert identify_language("12345 !!!")["language"] == "unknown"


# ------------------------------------------------------------- signals
def test_repetition_and_corruption_signals_measure_their_targets():
    repetitive = "\n".join(["the same line over and over"] * 20)
    signals = document_signals(repetitive)
    assert signals["line_repetition"] > 0.9
    assert signals["top_line_share"] == 1.0

    degenerate = "a" * 500
    assert document_signals(degenerate)["char_run_ratio"] > 0.99

    corrupted = "good text with \ufffd broken chars \ufffd"
    assert document_signals(corrupted)["replacement_char_ratio"] > 0

    clean = document_signals(ENGLISH)
    assert clean["line_repetition"] == 0.0
    assert clean["printable_ratio"] > 0.99


# ------------------------------------------------------------- clean stage
def _doc(content, name="src.txt", **kwargs):
    return PipelineDocument.from_text(content, name, **kwargs)


def test_clean_stage_keeps_good_documents_and_records_evidence():
    stage = CleanStage()
    result = stage.run([_doc(ENGLISH), _doc(BENGALI, "bn.txt")], context=None)
    assert len(result.kept) == 2
    assert result.removed == []

    for document in result.kept:
        assert document.metadata["cleaning"]["signals"]
        assert document.metadata["cleaned_hash"]
        assert document.provenance.processing_history[-1].stage == "clean"

    languages = {d.metadata["cleaning"]["language"]["language"] for d in result.kept}
    assert languages == {"en", "bn"}


def test_clean_stage_removes_with_reason_and_measured_evidence():
    stage = CleanStage()
    short = _doc("tiny", "short.txt")
    spam = _doc("\n".join(["buy now buy now buy now"] * 30), "spam.txt")

    result = stage.run([short, spam], context=None)
    reasons = {entry.reason for entry in result.removed}
    assert "too_short" in reasons
    assert "repetitive_lines" in reasons or "repetitive_ngrams" in reasons
    for entry in result.removed:
        assert entry.evidence["length"]["chars"] > 0  # measurements, not assertions
        assert "signals" in entry.evidence


def test_language_filtering_is_opt_in_not_default():
    # default policy must NOT drop the Bengali document (minority-language protection)
    default_result = CleanStage().run([_doc(BENGALI, "bn.txt")], context=None)
    assert len(default_result.kept) == 1

    # explicit opt-in filters it, with the reason recorded
    english_only = CleanStage(CleaningPolicy(allowed_languages={"en"}))
    result = english_only.run([_doc(BENGALI, "bn.txt"), _doc(ENGLISH, "en.txt")], context=None)
    assert len(result.kept) == 1
    assert result.removed[0].reason == "language_filtered"
    assert result.removed[0].evidence["language"]["script"] == "bengali"


def test_license_gate_is_opt_in():
    doc = _doc(ENGLISH, "en.txt")
    doc.provenance.license = "unknown"
    result = CleanStage(CleaningPolicy(allowed_licenses={"mit"})).run([doc], context=None)
    assert result.removed[0].reason == "license_filtered"
