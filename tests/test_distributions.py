"""Tests for sequence-length and mixture analysis."""
from training_data_bot.analysis import mixture_profile, record_token_count, sequence_length_profile
from training_data_bot.core.records import Evidence, GenerationProvenance, TrainingRecord


def _record(tokens_hint: int, family="pretraining", language="en", split="train"):
    text = " ".join(f"w{i}" for i in range(tokens_hint))
    record = TrainingRecord(
        task_family=family,
        text=text if family == "pretraining" else None,
        prompt=text if family != "pretraining" else None,
        completion="short answer" if family != "pretraining" else None,
        language=language,
        evidence=Evidence(document_ids=["d"], source_ids=["s"]),
        provenance=GenerationProvenance(generator_id="t", model_id="none", prompt_version="v1"),
    ).with_record_id()
    record.split = split
    return record


def test_token_count_scales_with_text_length():
    assert record_token_count(_record(50)) > record_token_count(_record(10))
    assert record_token_count(_record(0)) >= 0


def test_sequence_length_profile_reports_distribution_and_windows():
    records = (
        [_record(30, split="train") for _ in range(5)]
        + [_record(600, split="train")]
        + [_record(10, family="sft_prompt_completion", split="test")]
    )
    profile = sequence_length_profile(records)
    assert profile["records"] == 7
    assert "NOT tokenizer parity" in profile["token_estimate_basis"]
    pretraining = profile["families"]["pretraining"]
    assert pretraining["min"] <= pretraining["median"] <= pretraining["p95"] <= pretraining["max"]
    assert profile["context_windows"]["512"]["exceeding"] >= 1
    assert profile["context_windows"]["8192"]["exceeding"] == 0
    assert 0 < profile["context_windows"]["512"]["share"] < 1


def test_empty_profile_is_honest():
    assert sequence_length_profile([])["records"] == 0


def test_mixture_profile_measures_shares_and_entropy():
    records = (
        [_record(5, language="en", split="train") for _ in range(3)]
        + [_record(5, language="bn", split="test") for _ in range(1)]
        + [_record(5, family="preference", split="train") for _ in range(2)]
    )
    mixture = mixture_profile(records)
    assert mixture["records"] == 6
    assert mixture["by_language"] == {"en": 4, "bn": 2} or mixture["by_language"] == {"en": 5, "bn": 1}
    assert mixture["entropy_bits"]["language"] > 0
    # a perfectly balanced two-way mixture has exactly 1 bit of entropy
    balanced = mixture_profile([_record(1, language="en"), _record(1, language="bn")])
    assert abs(balanced["entropy_bits"]["language"] - 1.0) < 1e-9
