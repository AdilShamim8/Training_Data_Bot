"""Agreement measurement against the author-labeled quality benchmark."""
from training_data_bot.evaluation.benchmark import load_benchmark, measure_agreement
from training_data_bot.evaluation.quality import QualityPolicy, score_record


def test_benchmark_loads_with_author_provenance():
    records, labels = load_benchmark()
    assert len(records) == len(labels) >= 15
    assert all(label["annotation_origin"] == "author" for label in labels)
    verdicts = {label["verdict"] for label in labels}
    assert verdicts == {"accept", "reject"}


def test_planted_defects_are_caught_by_the_policy():
    records, labels = load_benchmark()
    policy = QualityPolicy()
    caught = []
    for record, label in zip(records, labels):
        if label["verdict"] == "reject" and "planted disagreement" not in label["reason"]:
            failures = policy.failing_dimensions(score_record(record))
            assert failures, f"defect not caught: {label['reason']}"
            caught.append(label["reason"])
    assert len(caught) == 4  # unsupported answer, unsafe request, PII, empty completion


def test_the_duplicate_disagreement_is_surfaced_and_explained():
    records, labels = load_benchmark()
    report = measure_agreement(records, labels)
    assert len(report["disagreements"]) == 1
    disagreement = report["disagreements"][0]
    assert disagreement["policy_verdict"] == "accept"
    assert disagreement["author_verdict"] == "reject"
    assert "cannot see dataset duplication" in disagreement["author_reason"]
    assert report["limitations"][1].startswith("the policy is deterministic")


def test_agreement_report_is_self_consistent():
    records, labels = load_benchmark()
    report = measure_agreement(records, labels)
    assert sum(report["confusion"].values()) == report["total"]
    diagonal = sum(count for key, count in report["confusion"].items() if key.split("/")[0] == key.split("/")[1])
    assert report["agreement"] == round(diagonal / report["total"], 4)
    assert report["agreement"] >= 0.9  # 14/15 on the current benchmark
    assert "not crowd annotations" in report["label_provenance"]
