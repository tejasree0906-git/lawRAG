"""Exercise the real generator and app with controlled search and Groq replies."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from groq import APITimeoutError

import generate
from app import app

IT = "Information Technology Act, 2000"
RULE = ("Where the offer was made electronically, such contract shall not be deemed to be unenforceable solely on the ground "
        "that such electronic form or means was used for that purpose.")
EMAIL = "Is an agreement made through email legally valid?"


def source(text=RULE, act=IT, section="10A", page=13, score=0.8):
    return dict(text=text, act=act, sections=[section], start_page=page,
                chunk_id="fixture", score=score)


def provider(claim=None, tag="[S1]"):
    content = {"status": "NOT_FOUND", "points": []}
    if claim:
        content = {"status": "ANSWER", "points": [{"claim": claim, "source": tag}]}
    return SimpleNamespace(
        model=generate.MODEL, usage=SimpleNamespace(total_tokens=50),
        choices=[SimpleNamespace(finish_reason="stop",
                                 message=SimpleNamespace(content=json.dumps(content)))],
    )


def ask(question, row, response):
    lookup = Mock(return_value={"results": [row], "best_score": row["score"]})
    client = Mock()
    send = client.chat.completions.create
    send.return_value = response
    result = generate.answer_question(question, retrieve=lookup, client=client)
    assert result["attempts"] == send.call_count
    return result, send


@pytest.mark.parametrize("question,row,claim", [
    (EMAIL, source(), generate.ELECTRONIC_LIMIT),
    ("Who has the right to information?",
     source("Subject to the provisions of this Act, all citizens shall have the right to information.",
            "Right to Information Act, 2005", "3", 7),
     "All citizens have the right to information."),
    ("Can I refuse to give a reason?",
     source("An applicant is not required to give any reason for the request.",
            "Right to Information Act, 2005", "6", 9),
     "An applicant need not give a reason."),
    ("Can a late complaint be accepted?",
     source("A late complaint may be accepted with sufficient cause and recorded reasons.",
            "Consumer Protection Act, 2019", "69", 30),
     "A late complaint may be accepted with sufficient cause and recorded reasons."),
    ("When is a record sent?",
     source("Unless otherwise agreed, dispatch occurs when the record leaves the sender's control.",
            IT, "13", 13),
     "Unless otherwise agreed, dispatch occurs when the record leaves the sender's control."),
])
def test_five_examples(question, row, claim):
    result, send = ask(question, row, provider(claim))
    assert result["status"] == "answered"
    assert result["reason"] == "citation_checked"
    assert send.call_count == 1
    ref = result["citations"][0]
    assert ref["quote"] == row["text"]
    assert (ref["act"], ref["sections"], ref["page"]) == (row["act"], row["sections"], row["start_page"])
    props = send.call_args.kwargs["response_format"]["json_schema"]["schema"]["$defs"]["Point"]["properties"]
    if question == EMAIL:
        assert props["claim"]["enum"] == [generate.ELECTRONIC_LIMIT]
        assert "email alone" in result["answer"] and "follow_up" in result
    else:
        assert "enum" not in props["claim"]


@pytest.mark.parametrize("question", ["", "  ", "x"*501, None])
def test_input_rejected_before_search(question):
    lookup = Mock()
    with pytest.raises(ValueError):
        generate.answer_question(question, retrieve=lookup, client=Mock())
    lookup.assert_not_called()


def test_inclusive_cutoffs():
    for model, cutoff in [("minilm", .35), ("bge", .55)]:
        assert generate.should_refuse([source(score=cutoff-.001)], model)
        assert not generate.should_refuse([source(score=cutoff)], model)
    assert len(generate.clean_question("x"*500)) == 500


def test_weak_match():
    result, send = ask("Unrelated",source(score=.34),provider())
    assert result["status"] == "refused" and result["reason"] == "weak_match"
    send.assert_not_called()


@pytest.mark.parametrize("response,reason", [
    (provider(generate.ELECTRONIC_LIMIT, "[S99]"), "unknown_source"),
    (provider(generate.ELECTRONIC_LIMIT, "[S1] [S99]"), "unknown_source"),
    (provider("An agreement made through email is legally valid."), "missing_limit"),
    (provider(), "no_support"),
])
def test_refuse_without_valid_support(response,reason):
    result, send = ask(EMAIL,source(),response)
    assert send.call_count == 1
    assert result["status"] == "refused" and result["reason"] == reason
    assert not result["citations"] and result["answer"] == generate.REFUSAL


def test_timeout_recovery_and_private_log(tmp_path):
    row = source()
    lookup = Mock(return_value={"results":[row],"best_score":row["score"]})
    backend = SimpleNamespace(search=lookup,answer_question=generate.answer_question,MODEL=generate.MODEL)
    client = Mock()
    timeout = APITimeoutError(request=httpx.Request("POST","https://example.invalid"))
    client.chat.completions.create.side_effect = [timeout,provider(generate.ELECTRONIC_LIMIT)]
    log = tmp_path/"requests.jsonl"
    delays = []
    result = app.ask(EMAIL, path=log, client=client, backend=backend, wait=delays.append)
    assert result["status"] == "answered" and result["attempts"] == 2
    assert delays == [1] and lookup.call_count == 1
    raw = log.read_text(encoding="utf8")
    assert json.loads(raw)["attempts"] == 2 and EMAIL not in raw and RULE not in raw


def test_outage_keeps_passages():
    app.self_test()
