"""Regression checks independent of the reserved evaluation questions."""
from types import SimpleNamespace as Obj
from unittest.mock import Mock
import json
import httpx
import pytest
from groq import BadRequestError, RateLimitError, APITimeoutError
from app import app
import generate
import grounding
from evidence_check import quantities, verify_points


def passage(text, number="4", key="one"):
    return dict(act="Example", sections=[number], chunk_id=key, score=.8, text=text, start_page=2)


def point(claim, row):
    return dict(tag="[S1]", act=row["act"], sections=row["sections"], chunk_id=row["chunk_id"],
                quote=row["text"], claim=claim, page=row["start_page"], limited_ground=False)


@pytest.mark.parametrize("left,right", [
    ("two hundred and fifty rupees", "₹250"), ("twenty-four hours", "24 hours"),
    ("one hundred and twenty days", "120 days"), ("fifty lakh rupees", "₹50,00,000"),
    ("twenty five per cent", "25%")
])
def test_full_units(left, right):
    assert quantities(left) and quantities(left) == quantities(right)


@pytest.mark.parametrize("invented", ["₹1,000", "ten thousand rupees", "two years", "twelve days"])
def test_no_invented_amount_or_unit(invented):
    row = passage("A library can charge a fee of up to twelve thousand rupees.")
    p = point(f"A library can charge a fee of up to {invented}.", row)
    assert verify_points([p], {"[S1]": row}) == ([], "unsupported_quantity")


def test_continuation_requires_same_section():
    a = passage("Library services include books.")
    b = passage("Library services include newspapers and magazines.", key="two")
    p = point("Library services include newspapers and magazines.", a)
    points, _ = verify_points([p], {"[S1]": a, "[S2]": b})
    assert [x["tag"] for x in points] == ["[S1]", "[S2]"]
    assert points[1]["quote"] == b["text"] and points[1]["chunk_id"] == "two"
    other = dict(b, sections=["4A"])
    wrong, _ = verify_points([p], {"[S1]": a, "[S2]": other})
    assert not wrong


def test_specific_topic_beats_generic_overlap():
    a = passage("The library accepts returns.")
    b = passage("The library handles lost membership card requests.", "4A", "two")
    p = point("The library accepts returns.", a)
    assert verify_points([p], {"[S1]": a, "[S2]": b},
                         "How does the library handle lost membership cards?")[1] == "topic_mismatch"


def test_distinct_routes_survive_ranking():
    def section(n, title):
        return {"act":"Example", "section":n, "title":title}
    ranked = [(2, section("5", "Procedure"), []), (1, section("6", "Returns"), []),
              (.4, section("7", "Library membership"), [])]
    kept = grounding.candidate_sections("Library membership", ranked,
                                        {("Example", "6"):.85}, False)
    assert [item[1]["section"] for item in kept] == ["5","6","7"]
    assert grounding.candidate_sections("Section 5A", ranked, {}, False) == []


def test_explicit_scope():
    names, nums = grounding.scope("What does Section 10A of the IT Act cover?")
    assert nums == {"10A"} and names == ["Information Technology"]


def provider_error(kind, status, code, delay=""):
    request = httpx.Request("POST", "https://example.invalid")
    return kind("test", response=httpx.Response(status, request=request,
                headers={"retry-after":delay}), body={"code":code})


def simulate(responses):
    row = passage("A library may lend books for up to fourteen days.")
    backend = Obj(search=Mock(return_value=dict(results=[row],best_score=.8)),
                  answer_question=generate.answer_question, MODEL=generate.MODEL)
    client = Mock()
    send = client.chat.completions.create
    send.side_effect = responses
    result = app.run_with_retries("May a library lend books?",backend,client=client,wait=lambda _:None)
    assert backend.search.call_count == 1 and result["attempts"] == send.call_count
    return result, send


@pytest.mark.parametrize("tag,status", [("[S1]","answered"),("[S99]","refused")])
def test_schema_recovery_still_checks_sources(tag, status):
    reply = json.dumps(dict(status="ANSWER", points=[
        dict(claim="A library may lend books for up to 14 days.", source=tag)]))
    response = Obj(model=generate.MODEL,usage=None,
                   choices=[Obj(message=Obj(content=reply),finish_reason="stop")])
    result, send = simulate([provider_error(BadRequestError,400,"json_validate_failed"),response])
    assert result["status"] == status and send.call_count == 2
    assert send.call_args.kwargs["response_format"] == {"type":"json_object"}


def test_non_schema_bad_request_stops():
    result, send = simulate([provider_error(BadRequestError,400,"bad_argument")])
    assert result["status"] == "service_error" and send.call_count == 1


def test_long_rate_limit_never_burns_retries():
    result, send = simulate([provider_error(RateLimitError,429,"rate_limit_exceeded","864")])
    assert result["reason"] == "RateLimitError" and send.call_count == 1


def test_retry_budget_on_late_schema_error():
    timeout = APITimeoutError(request=httpx.Request("POST","https://example.invalid"))
    result, send = simulate([timeout,timeout,provider_error(BadRequestError,400,"json_validate_failed")])
    assert result["status"] == "service_error" and send.call_count == 3


@pytest.mark.parametrize("source,claim,missing", [
    ("Readers may return books within seven days of borrowing.",
     "Readers may return books.", "within seven days of borrowing"),
    ("Readers may borrow books except rare manuscripts.",
     "Readers may borrow books.", "except rare manuscripts"),
    ("Readers may borrow books. Provided that no visitor may borrow a rare manuscript.",
     "Readers may borrow books.", "Provided that no visitor may borrow a rare manuscript."),
    ("Whoever intentionally damages a book, may lose library access.",
     "A reader who damages a book may lose library access.", "intentionally damages a book"),
    ("Readers may borrow items. Explanation.—An item means a printed book.",
     "Readers may borrow items.", "An item means a printed book."),
])
def test_short_rule_flags_unmentioned_limits(source, claim, missing):
    row = passage(source)
    sources = {"[S1]": row}
    assert generate.clause_checks(source)
    points = generate.preserve_limits([point(claim, row)], sources)
    checked, reason = verify_points(points, sources)
    assert reason == "citation_checked" and len(checked) == 2
    assert checked[-1]["origin"] == "source_warning"
    assert missing in checked[-1]["claim"] and missing in checked[-1]["quote"]
    assert checked[-1]["tag"] == "[S1]"


def test_no_duplicate_deadline_or_borrowed_exception():
    row = passage("Readers may return books within seven days of borrowing.")
    another = passage("Readers may borrow books except rare manuscripts.", "5", "two")
    points = [point("Readers may return books within 7 days of borrowing.", row)]
    assert generate.preserve_limits(points, {"[S1]": row, "[S2]": another}) == points


def test_incomplete_passage_cannot_supply_an_extra_condition():
    row = passage("Readers may return books within seven days of borrowing.", key="book:45-100")
    points = [point("Readers may return books.", row)]
    assert generate.preserve_limits(points, {"[S1]": row}) == points
