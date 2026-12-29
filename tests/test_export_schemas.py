"""Tests for the TRL-mirroring schema conformance validators."""
from training_data_bot.exporters import conforms


def test_language_modeling_requires_text():
    assert conforms({"text": "hello"}, "language_modeling") == []
    assert conforms({"text": "  "}, "language_modeling")
    assert conforms({}, "language_modeling")


def test_prompt_completion_standard_and_conversational():
    assert conforms({"prompt": "The sky is", "completion": " blue."}, "prompt_completion") == []
    conversational = {
        "prompt": [{"role": "user", "content": "What color is the sky?"}],
        "completion": [{"role": "assistant", "content": "It is blue."}],
    }
    assert conforms(conversational, "prompt_completion") == []
    assert conforms({"prompt": "p", "completion": ""}, "prompt_completion")


def test_conversational_role_and_ordering_rules():
    valid = {
        "messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
    }
    assert conforms(valid, "conversational") == []

    bad_role = {"messages": [{"role": "wizard", "content": "x"}]}
    errors = conforms(bad_role, "conversational")
    assert any("role" in e for e in errors)

    ends_with_user = {
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a"},
            {"role": "user", "content": "again"},
        ]
    }
    assert any("end with an assistant" in e for e in conforms(ends_with_user, "conversational"))


def test_tool_use_requires_tools_and_activity():
    good = {
        "tools": [{"type": "function", "function": {"name": "f"}}],
        "messages": [
            {"role": "user", "content": "run it"},
            {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "f"}}]},
            {"role": "tool", "name": "f", "content": "done"},
            {"role": "assistant", "content": "Finished"},
        ],
    }
    assert conforms(good, "tool_use") == []
    no_tools = {"tools": [], "messages": good["messages"]}
    assert any("'tools'" in e for e in conforms(no_tools, "tool_use"))
    no_activity = {"tools": good["tools"], "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]}
    assert any("tool call" in e for e in conforms(no_activity, "tool_use"))


def test_preference_explicit_and_implicit():
    explicit = {"prompt": "The sky is", "chosen": " blue.", "rejected": " green."}
    assert conforms(explicit, "preference") == []
    assert any("differ" in e for e in conforms({**explicit, "rejected": " blue."}, "preference"))
    implicit = {
        "chosen": [
            {"role": "user", "content": "What color?"},
            {"role": "assistant", "content": "Blue."},
        ],
        "rejected": [
            {"role": "user", "content": "What color?"},
            {"role": "assistant", "content": "Green."},
        ],
    }
    assert conforms(implicit, "preference_implicit") == []


def test_prompt_only_forms():
    assert conforms({"prompt": "The sky is"}, "prompt_only") == []
    ok_messages = {"prompt": [{"role": "user", "content": "Solve it"}]}
    assert conforms(ok_messages, "prompt_only") == []
    bad_messages = {"prompt": [{"role": "assistant", "content": "done"}]}
    assert any("user/tool" in e for e in conforms(bad_messages, "prompt_only"))


def test_unpaired_preference_label_must_be_bool():
    good = {"prompt": "p", "completion": "c", "label": True}
    assert conforms(good, "unpaired_preference") == []
    assert any("'label'" in e for e in conforms({"prompt": "p", "completion": "c", "label": "yes"}, "unpaired_preference"))


def test_unknown_dataset_type_is_an_error():
    assert conforms({}, "nonsense") == ["unknown dataset type 'nonsense'"]
