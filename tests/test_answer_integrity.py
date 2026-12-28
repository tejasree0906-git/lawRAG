"""Exercise the reader's evidence boundaries with controlled provider outputs."""
import json
from types import SimpleNamespace as Obj
from unittest.mock import Mock

import httpx
import pytest
from groq import APITimeoutError

import generate
from app import app
from evidence_check import verify_points
from qualifications import preserve_conditions


def source(text, section="4", key="sample"):
    return dict(text=text, act="Library Act, 2000", sections=[section],
                chunk_id=key, start_page=2, score=.8)


LOANS = source("Borrowers may keep library books for up to fourteen days.")
CLAIM = "Borrowers may keep books for up to 14 days."


def response(claim=CLAIM, tag="[S1]", *, model=generate.MODEL, finish="stop"):
    points = [dict(claim=claim, source=tag)] if claim else []
    data = dict(status="ANSWER" if points else "NOT_FOUND", points=points)
    return Obj(model=model, usage=Obj(total_tokens=25),
               choices=[Obj(finish_reason=finish, message=Obj(content=json.dumps(data)))])


def submit(tmp_path, replies, rows=None, question="How long may borrowers keep library books?"):
    search = Mock(return_value=dict(results=rows or [LOANS], best_score=.8))
    backend = Obj(search=search, answer_question=generate.answer_question, MODEL=generate.MODEL)
    client = Mock()
    send = client.chat.completions.create
    send.side_effect = replies
    path = tmp_path / "log.jsonl"
    result = app.ask(question, path=path, backend=backend, client=client, wait=lambda _: None)
    assert search.call_count == 1
    assert result["attempts"] == send.call_count
    log = path.read_text(encoding="utf8")
    assert question not in log and CLAIM not in log
    assert json.loads(log)["attempts"] == send.call_count
    return result, send


def test_only_real_keys_and_same_section_continuations_in_schema(tmp_path):
    rows = [LOANS, source("Returns are free.", key="more"),
            source("Staff members process late returns.", "5", "staff")]
    result, send = submit(tmp_path, [response()], rows)
    schema = send.call_args.kwargs["response_format"]["json_schema"]["schema"]
    options = schema["$defs"]["Point"]["properties"]["source"]["enum"]
    assert set(options) == {"[S1]", "[S2]", "[S3]", "[S1] [S2]"}
    assert result["status"] == "answered"


@pytest.mark.parametrize("bad,reason", [
    (response(tag="Section 4"), "unknown_source"),
    (response(tag="[S99]"), "unknown_source"),
    (response(tag="[S1] [S2]"), "mixed_provisions"),
    (response("Section 99 says borrowers can keep books."), "invalid_claim"),
])
def test_new_attempt_does_not_relabel_a_bad_draft(tmp_path, bad, reason):
    rows = [LOANS, source("Fines are payable on return.", "5", "fines")]
    result, send = submit(tmp_path, [bad, response()], rows)
    assert result["retry_reason"] == reason and result["attempts"] == 2
    assert result["status"] == "answered" and result["tokens"] == 50
    assert [p["claim"] for p in result["citations"]] == [CLAIM]
    first, second = [call.kwargs["messages"] for call in send.call_args_list]
    assert first[1] == second[1] and first[0] != second[0]
    assert bad.choices[0].message.content not in str(second)


@pytest.mark.parametrize("second,status,reason", [
    (response(tag="[S88]"), "refused", "unknown_source"),
    (response("Borrowers may keep books for 99 days."), "refused", "unsupported_quantity"),
    (response("Page 99 mentions books."), "refused", "invalid_claim"),
    (response(None), "refused", "no_support"),
    (response(model="unexpected"), "service_error", "unexpected_model"),
    (response(finish="length"), "service_error", "incomplete_response"),
    (APITimeoutError(request=httpx.Request("POST", "https://example.invalid")),
     "service_error", "APITimeoutError"),
])
def test_failed_correction_never_displays_the_draft(tmp_path, second, status, reason):
    result, send = submit(tmp_path, [response(tag="[S9]"), second])
    assert result["status"] == status and result["reason"] == reason
    assert send.call_count == 2 and not result["citations"]


def test_no_retry_after_provider_refusal(tmp_path):
    result, send = submit(tmp_path, [response(None)])
    assert send.call_count == 1 and result["reason"] == "no_support"


def test_split_claim_cannot_pool_different_provisions():
    rows = {"[S1]": LOANS, "[S2]": source("Other loans last 99 days.", "5", "other")}
    points = [dict(tag=t, act=r["act"], sections=r["sections"],
                   claim="Borrowers can keep library books for 99 days.") for t, r in rows.items()]
    assert verify_points(points, rows) == ([], "mixed_provisions")


RULE = ("Nothing contained in sections 2, 3 and 4 shall confer a right to "
        "demand that the library lend rare books.")
QUESTION = "Do sections 2, 3 and 4 give readers the right to demand rare books?"
NEGATIVE = "Sections 2, 3 and 4 do not give readers the right to demand rare books."


@pytest.mark.parametrize("claim", [NEGATIVE, "No, " + NEGATIVE.lower(), "No. " + NEGATIVE])
def test_repeated_subject_is_not_a_new_citation(tmp_path, claim):
    row = source(RULE, "5")
    result, send = submit(tmp_path, [response(claim)], [row], QUESTION)
    assert result["status"] == "answered" and send.call_count == 1
    assert result["answer"].startswith("These provisions do not give")
    assert result["citations"][0]["sections"] == ["5"]
    assert result["citations"][0]["quote"] == RULE


@pytest.mark.parametrize("question,rule,claim", [
    (QUESTION, RULE, NEGATIVE.replace("3 and 4", "3 and 9")),
    (QUESTION, RULE, NEGATIVE.replace("do not give", "give")),
    (QUESTION, RULE, NEGATIVE + " See section 6."),
    (QUESTION, RULE, NEGATIVE + " [S2]"),
    (QUESTION.replace("and 4", "and 5"), RULE, NEGATIVE),
    (QUESTION, RULE.replace("and 4", "and 5"), NEGATIVE),
])
def test_unverified_reference_is_never_removed(question, rule, claim):
    message = response(claim).choices[0].message.content
    assert generate.check_reply(message, {"[S1]": source(rule)}, question) == ([], "invalid_claim")


@pytest.mark.parametrize("prep,source_prep", [("for", "for the purposes of"), ("under", "under")])
def test_list_as_scope_not_source(tmp_path, prep, source_prep):
    question = "What is the deadline under sections 14 and 20?"
    rule = f"Return books {source_prep} sections 14 and 20 within seven days."
    claim = f"Return books {prep} sections\u202f14 and\u202f20 within 7 days."
    result, send = submit(tmp_path, [response(claim)], [source(rule)], question)
    assert send.call_count == 1 and result["status"] == "answered"
    assert "these provisions within 7 days" in result["answer"]
    assert result["citations"][0]["sections"] == ["4"]


@pytest.mark.parametrize("claim", [
    "Return books under sections 2 and 3 to 5.",
    "Return books under sections 2 and 3(a).",
    "Return books under sections 2 and 30.",
    "Return books under sections 2 and 3. See page 6.",
    "Return books for sections 2 and 3.",
    "Return books. See sections 2 and 3.",
])
def test_cannot_launder_numeric_reference(claim):
    question = "How can I return books under sections 2 and 3?"
    row = source("Return books under sections 2 and 3 within seven days.")
    raw = response(claim).choices[0].message.content
    assert generate.check_reply(raw, {"[S1]": row}, question) == ([], "invalid_claim")


OVERRIDE = ("7. Act to have overriding effect.—The provisions of this Act shall have effect "
            "notwithstanding anything inconsistent therewith contained in the Lending Act, "
            "1980 (1 of 1980), and any other law for the time being in force or in any "
            "instrument having effect by virtue of any law other than this Act.")


def test_preserve_conflict_limit_after_editing(tmp_path):
    row = source(OVERRIDE, "7")
    other = source("The library may only issue a notice if the other rules apply.", "8", "other")
    result, _ = submit(tmp_path, [response("The Library Act overrides the Lending Act.")],
                       [row, other], "When does the Library Act override the Lending Act?")
    assert result["status"] == "answered"
    assert "only where their provisions conflict" in result["answer"]
    assert "Lending Act, 1980" in result["answer"]
    assert result["citations"][0]["quote"] == OVERRIDE


def test_written_terms_also_cover_partial_agreements(tmp_path):
    row = source("For all of the issues involved in the consumer dispute or with respect "
                 "to only some of the issues, terms of the agreement must be in writing.")
    result, _ = submit(tmp_path, [response("The agreement must be in writing.")],
                       [row], "What if only some issues in a consumer dispute are settled?")
    assert "only some of the issues" in result["answer"]
    assert all(c["quote"] == row["text"] for c in result["citations"])


def test_different_priority_clause_never_gets_this_paraphrase():
    row = source(OVERRIDE + " Provided that some rights are protected.", "7")
    raw = response("The Library Act overrides the Lending Act.").choices[0].message.content
    src = {"[S1]": row}
    points, _ = generate.check_reply(raw, src)
    assert points and preserve_conditions(points, src)[0]["origin"] == "model"
