"""LawRAG • Streamlit reading room, request handling and local diagnostics."""

import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

LOG = ROOT / "logs" / "requests.jsonl"
os.environ.setdefault("HF_HOME", str(ROOT / "model_cache"))
if (ROOT / "model_cache/hub/models--sentence-transformers--all-MiniLM-L6-v2/refs/main").is_file():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

# These are the original India Code PDFs used to build the index.
ACTS = {
    "Information Technology Act, 2000": "770a7d02-48f2-4274-bab9-10d0f48ee264",
    "Right to Information Act, 2005": "78f68a27-8902-4081-8d53-a3932264ca52",
    "Consumer Protection Act, 2019": "0fafbf84-a511-49f7-a923-9bc4f5c54e68",
}
EXAMPLES = {
    "Email agreements": "Is an agreement made through email legally valid?",
    "Right to information": "Who has the right to obtain information under the RTI Act?",
    "Consumer complaint deadlines": "What is the limitation period for filing a consumer complaint?",
}


def build_id():
    """Use a local fingerprint until a packaged release supplies an ID."""
    commit = os.environ.get("LAWRAG_RELEASE_SHA", "").strip().lower()
    if len(commit) == 40 and all(ch in "0123456789abcdef" for ch in commit):
        return "git-" + commit[:12]
    digest = hashlib.sha256()
    for path in (Path(__file__), SRC / "grounding.py", SRC / "qualifications.py", SRC / "evidence_check.py",
                 SRC / "generate.py", SRC / "search.py",
                 ROOT / "requirements.txt", ROOT / "data/processed/index_report.json"):
        if path.is_file():
            digest.update(path.read_bytes())
    return "dev-" + digest.hexdigest()[:10]


BUILD = build_id()
VERSIONS = {name: version(name) for name in
            ("streamlit", "groq", "sentence-transformers", "chromadb")}


# 1. Keep the same five passages if a temporary failure needs another try.
TEMPORARY = {"APITimeoutError", "APIConnectionError", "InternalServerError",
             "RateLimitError", "ConflictError"}


def run_with_retries(question, backend, wait=time.sleep, client=None):
    # This cache lives for just one question. It is never shared between people.
    lookup = lru_cache(maxsize=1)(backend.search)
    attempts = 0
    try:
        for delay in (0, 1, 2):
            if delay:
                wait(delay)
            # generate.py already sets timeout=20 and max_retries=0.
            result = backend.answer_question(question, retrieve=lookup, client=client,
                                             schema_retry=(attempts == 0))
            attempts += result["attempts"]
            if (result["status"] != "service_error" or result["reason"] not in TEMPORARY
                    or result.get("stop_retry") or attempts >= 3):
                break
        result["attempts"] = attempts
        return result
    finally:
        lookup.cache_clear()


# 2. Log only operational information. Never serialise the whole answer.
def log_request(result, duration, model, path):
    score = result.get("best_score")
    record = {
        "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "build": BUILD, "versions": VERSIONS,
        "status": result["status"], "reason": result["reason"],
        "latency_ms": round(duration * 1000, 1),
        "score": round(score, 5) if isinstance(score, (float, int)) and math.isfinite(score) else None,
        "k": 5, "retrieval": "R02+sections", "threshold": result.get("threshold"),
        "requested_model": model, "response_model": result.get("model"),
        "attempts": result["attempts"],
        "retry_reason": result.get("retry_reason"),
        "tokens": result.get("tokens"),
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, allow_nan=False) + "\n")
        return True
    except OSError:
        return False  # A log write failure should not erase a useful answer.


def ask(question, *, path=LOG, backend=None, wait=time.sleep, client=None):
    """One submission produces one result and one log row, even after retries."""
    started = time.perf_counter()
    if not 1 <= len(question.strip()) <= 500:
        raise ValueError("Enter a question with 1 to 500 characters.")
    try:
        if backend is None:
            import generate as backend  # Load the large search libraries on first use.
        result = run_with_retries(question.strip(), backend, wait, client)
    except Exception as error:
        # Display neither the exception message nor credentials or local paths.
        result = {"status": "app_error", "reason": type(error).__name__,
                  "attempts": 0, "passages": [], "citations": []}
    elapsed = time.perf_counter() - started
    result["logged"] = log_request(result, elapsed, getattr(backend, "MODEL", None), path)
    result["elapsed"] = elapsed
    return result


def summary(path=LOG):
    """Summarise the local log in the terminal, away from the public UI."""
    if not path.exists():
        print("No requests logged yet.")
        return
    counts, times, errors = Counter(), [], Counter()
    skipped = 0
    with path.open(encoding="utf-8") as file:
        for line in file:
            try:
                row = json.loads(line)
                status, reason, ms = row["status"], row["reason"], float(row["latency_ms"])
            except (ValueError, KeyError, TypeError):
                skipped += 1
                continue
            counts[status] += 1
            times.append(ms)
            if status in ("service_error", "app_error"):
                errors[reason] += 1
    print("Requests:", len(times), "| By status:", dict(counts))
    print("Errors:", dict(errors), "| Unreadable rows:", skipped)
    if times:
        print(f"Median latency: {median(times):.1f} ms")


# 3. A local service-failure rehearsal. No API key, network or real log entries.
def self_test():
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace
    from unittest.mock import Mock
    import httpx
    from groq import APITimeoutError, AuthenticationError
    import generate

    test_row = {"text": "Practice passage.", "act": "Example Act", "sections": ["1"],
                "score": 0.8, "chunk_id": "demo", "start_page": 1}
    search = Mock(return_value={"results": [test_row], "best_score": 0.8})
    backend = SimpleNamespace(search=search, answer_question=generate.answer_question,
                              MODEL=generate.MODEL)
    request = httpx.Request("POST", "https://example.invalid")
    client = Mock()
    send = client.chat.completions.create
    example = "Private test question"
    with TemporaryDirectory() as folder:
        log = Path(folder) / "demo.jsonl"
        waits = []
        send.side_effect = APITimeoutError(request=request)
        result = ask(example, path=log, backend=backend, client=client, wait=waits.append)
        assert result["status"] == "service_error" and result["attempts"] == 3
        assert waits == [1, 2] and send.call_count == 3 and search.call_count == 1
        assert result["passages"] == [test_row]
        print("Simulated timeout passed | 3 attempts | waits 1s, 2s | passage retained")

        waits.clear()
        send.side_effect = AuthenticationError("SECRET_TEST_VALUE",
            response=httpx.Response(401, request=request), body=None)
        result = ask(example, path=log, backend=backend, client=client, wait=waits.append)
        assert result["reason"] == "AuthenticationError"
        assert result["attempts"] == 1 and not waits
        print("Simulated bad key passed | 1 attempt | no retry")

        search.return_value = {"results": [dict(test_row, score=0.1)], "best_score": 0.1}
        result = ask(example, path=log, backend=backend, client=client, wait=waits.append)
        assert result["status"] == "refused" and result["attempts"] == 0
        assert send.call_count == 4
        raw = log.read_text(encoding="utf-8")
        assert all(item not in raw for item in (example, test_row["text"], "SECRET_TEST_VALUE"))
        assert [json.loads(line)["attempts"] for line in raw.splitlines()] == [3, 1, 0]
        print("Weak match and log checks passed | 0 calls | 3 private test rows")


# 4. Show answers, verified passages and PDF pages.
def pdf_url(act, page=1):
    return f"https://indiacode.gov.in/server/api/core/bitstreams/{ACTS[act]}/content#page={int(page)}"


def present(question, result, ticket):
    """Keep identical claims together and number each verified passage only once."""
    status = result["status"]
    rows = {row["chunk_id"]: row for row in result.get("passages", [])}
    cards, numbers, claims = [], {}, {}
    if status == "service_error":
        points = [{"chunk_id": key} for key in rows]
    else:
        points = result.get("citations", []) if status == "answered" else []

    for point in points:
        row = rows.get(point["chunk_id"])
        if not row or row["act"] not in ACTS:
            status = "invalid_source"
            break
        text = " ".join(row["text"].split())
        quote = " ".join(point.get("quote", "").split())
        claim = point.get("claim", "").strip()
        if status == "answered" and (not claim or not quote or quote not in text):
            status = "invalid_source"
            break
        key = (row["chunk_id"], quote)
        if key not in numbers:
            start = int(row["start_page"])
            end = int(row.get("end_page", start))
            numbers[key] = len(cards) + 1
            cards.append({
                "act": row["act"], "section": ", ".join(row["sections"]),
                "page": str(start) if start == end else f"{start}–{end}",
                "url": pdf_url(row["act"], start), "quote": quote or text,
            })
        if claim:
            links = claims.setdefault(claim, [])
            if numbers[key] not in links:
                links.append(numbers[key])

    if status == "answered" and not claims:
        status = "invalid_source"
    if status == "invalid_source":
        cards, claims = [], {}
    return {
        "id": ticket, "question": question, "status": status,
        "claims": [{"text": line, "links": links} for line, links in claims.items()],
        "cards": cards, "follow": result.get("follow_up") if status == "answered" else None,
        "reason": result.get("reason"), "logged": result.get("logged", True),
    }


def screen_data(last=None):
    books = [{"name": act, "url": pdf_url(act)} for act in ACTS]
    return {"books": books, "examples": list(EXAMPLES.values()), "last": last, "build": BUILD}


def submit(state, answer=ask):
    """Only an Ask event can call the backend. Styling and reading stay in the browser."""
    event = state["reader"].get("request")
    if not isinstance(event, dict):
        return
    ticket = event.get("id")
    if not isinstance(ticket, str) or not 1 <= len(ticket) <= 80 or ticket == state.get("handled"):
        return
    state["handled"] = ticket
    question = event.get("question")
    if not isinstance(question, str) or not 1 <= len(question.strip()) <= 500:
        state["last"] = {"id": ticket, "status": "invalid"}
        return
    question = question.strip()
    state["last"] = present(question, answer(question), ticket)


def main():
    import streamlit as st
    st.set_page_config(page_title="LawRAG | Ask a question", layout="wide",
                       initial_sidebar_state="collapsed")
    st.html("""<style>
      [data-testid="stAppViewContainer"],[data-testid="stApp"] {background:white}
      [data-testid="stHeader"] {display:none}
      [data-testid="stMainBlockContainer"] {padding:0 0 16px;max-width:none}
      [data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] {gap:0}
    </style>""")
    reader = st.components.v2.component("lawrag_white", html=HTML, css=CSS, js=JS)
    reader(key="reader", data=screen_data(st.session_state.get("last")),
           on_request_change=lambda: submit(st.session_state))


HTML = r"""
<div id="lr" lang="en">
  <header>
    <div class="brand">
      <svg width="30" height="30" viewBox="0 0 32 32" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linejoin="round" aria-hidden="true">
        <path d="M16 9C12 6 7 5 2 6v19c5-1 10 0 14 3 4-3 9-4 14-3V6c-5-1-10 0-14 3Zm0 0v19"/>
        <path d="M6 12q3 0 6 1.5M6 17q3 0 6 1.5M20 13.5q3-1.5 6-1.5M20 18.5q3-1.5 6-1.5"/>
      </svg>LawRAG
    </div>
    <nav aria-label="Support">
      <button id="how" aria-expanded="false" aria-controls="guide">How it works</button>
      <button id="help" aria-expanded="false" aria-controls="guide">Help</button>
    </nav>
  </header>
  <aside id="guide" hidden></aside>
  <main>
    <section id="home">
      <h1>What would you like to know?</h1>
      <p class="scope">Ask a question about any of these three Acts. LawRAG searches only these PDFs.</p>
      <div id="books" aria-label="Available legal documents"></div>
      <form id="ask">
        <div class="line"><label for="q">Your question</label><span id="count">0 / 500</span></div>
        <textarea id="q" rows="3" maxlength="500" aria-describedby="privacy notice" placeholder="Type your question in English…"></textarea>
        <div id="notice" role="alert"></div>
        <p id="privacy">Leave out personal details. We may send your question and matching passages to Groq, the AI service that drafts the answer.</p>
        <button class="primary" id="send" type="submit">Ask Question <span aria-hidden="true">→</span></button>
      </form>
      <section class="examples"><h2>Try an example</h2><div id="ideas"></div></section>
    </section>
    <p id="waiting" role="status" tabindex="-1" hidden>Checking the three Acts…<small>The first search may take a moment.</small></p>
    <section id="reading" hidden>
      <button id="back"><span aria-hidden="true">←</span> Back</button>
      <div class="label">Your question</div>
      <h1 id="question" tabindex="-1"></h1>
      <section id="answer" aria-labelledby="heading">
        <h2 id="heading">Answer</h2>
        <div id="claims"></div>
        <button id="retry" class="outline" hidden>Try Again</button>
      </section>
      <section id="sources"><h2 id="sourceTitle">Sources</h2><div id="cards"></div></section>
      <button class="primary" id="another"><span aria-hidden="true">+</span> Ask Another Question</button>
    </section>
  </main>
  <footer>LawRAG explains what these documents say. It can’t tell you what to do in your own case.</footer>
</div>
"""

CSS = r"""
#lr{--accent:#721e3a;--ink:#391627;--gray:#625560;--rule:#e4cfd6;--soft:#fff8fa;color-scheme:light;background:white;font:16px/1.55 "Segoe UI",Arial,sans-serif;color:var(--ink);max-width:1000px;margin:0 auto;padding:6px 36px 18px;overflow-wrap:anywhere}
#lr *{box-sizing:border-box}
#lr [hidden]{display:none!important}
#lr button,#lr a,#lr textarea{font:inherit}
#lr button,#lr a{cursor:pointer;color:var(--accent);font-weight:600;background:white;border:0;min-height:44px;padding:0;display:inline-flex;align-items:center;justify-content:center;gap:8px;text-decoration:none}
#lr button:hover,#lr a:hover{color:#52132b;text-decoration:underline}
#lr :focus-visible{outline:3px solid #a0355a;outline-offset:3px}
#lr h1:focus,#lr #waiting:focus{outline:none}
#lr h1,#lr h2,#lr h3,#lr p{margin:0;color:inherit}
#lr header,#lr .line,#lr .brand,#lr nav,#lr .actions{display:flex;align-items:center;justify-content:space-between}
#lr header{min-height:74px;border-bottom:3px double #d2a5b5}
#lr .brand{font:700 clamp(26px,3vw,32px)/1.15 Georgia,serif;letter-spacing:-.9px;gap:9px}
#lr .brand svg{flex-shrink:0;stroke:transparent;background:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2048%2048%22%20stroke%3D%22%23721e3a%22%20stroke-width%3D%221.65%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%20fill%3D%22none%22%3E%3Cpath%20d%3D%22M24%204v36M15%2041h18M5%2013l19-4%2019%204M10%2012L3%2026h14zm28%200-7%2014h14zM3%2026a7.4%207.4%200%200%200%2014%200m14%200a7.4%207.4%200%200%200%2014%200%22%2F%3E%3C%2Fsvg%3E") no-repeat center}
#lr nav{gap:24px;font-size:15px}
#lr main,#lr aside,#lr footer{max-width:790px;margin:auto}
#lr aside{padding:16px 20px;margin:16px auto;background:var(--soft);border-radius:10px;font-size:15px}
#lr aside p+p{margin-top:8px}
#lr #home{padding-top:34px;position:relative;isolation:isolate}
#lr #home h1{font-weight:500;letter-spacing:-.5px}
@media(min-width:1001px){
 #lr #home:before,#lr #home:after{content:"";position:absolute;top:15px;width:160px;height:100px;z-index:-1;background:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2048%2048%22%20stroke%3D%22%23b67b90%22%20stroke-width%3D%221.65%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%20fill%3D%22none%22%3E%3Cpath%20d%3D%22M24%204v36M15%2041h18M5%2013l19-4%2019%204M10%2012L3%2026h14zm28%200-7%2014h14zM3%2026a7.4%207.4%200%200%200%2014%200m14%200a7.4%207.4%200%200%200%2014%200%22%2F%3E%3C%2Fsvg%3E") no-repeat center/47px;pointer-events:none}
 #lr #home:before{left:-102px}
 #lr #home:after{right:-102px;transform:scaleX(-1)}
}
@media(min-width:681px){
 #lr .book:after{content:"";position:absolute;right:13px;bottom:7px;width:35px;height:35px;background:center/contain no-repeat}
 #lr .book:nth-child(1):after{background-image:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2048%2048%22%20stroke%3D%22%23984862%22%20stroke-width%3D%221.65%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%20fill%3D%22none%22%3E%3Crect%20x%3D%227%22%20y%3D%229%22%20width%3D%2234%22%20height%3D%2224%22%20rx%3D%223%22%2F%3E%3Cpath%20d%3D%22M3%2037h42l-3%203H6zM20%2017l-5%204%205%204m8-8%205%204-5%204m-3-10-3%2012%22%2F%3E%3C%2Fsvg%3E")}
 #lr .book:nth-child(2):after{background-image:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2048%2048%22%20stroke%3D%22%23984862%22%20stroke-width%3D%221.65%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%20fill%3D%22none%22%3E%3Cpath%20d%3D%22M10%206h20l8%208v28H10zM30%206v9h8M16%2021h16m-16%206h16m-16%206h8%22%2F%3E%3Ccircle%20cx%3D%2219%22%20cy%3D%2214%22%20r%3D%222%22%2F%3E%3C%2Fsvg%3E")}
 #lr .book:nth-child(3):after{background-image:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2048%2048%22%20stroke%3D%22%23984862%22%20stroke-width%3D%221.65%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%20fill%3D%22none%22%3E%3Cpath%20d%3D%22M10%2015h28l3%2026H7zM17%2019V12a7%207%200%200%201%2014%200v7M17%2029l5%205%2010-11%22%2F%3E%3C%2Fsvg%3E")}
}
#lr h1{font-family:Georgia,serif;font-size:clamp(28px,3.5vw,38px);line-height:1.22;letter-spacing:-1.05px;font-weight:700}
#lr #home h1,#lr .scope{text-align:center}
#lr .scope{color:var(--gray);margin:10px auto 22px}
#lr #books{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
#lr .book{position:relative;background:var(--soft);box-shadow:inset 0 3px #923c5a;display:flex;align-items:flex-start;flex-direction:column;justify-content:space-between;padding:15px 17px;gap:12px;border:1px solid var(--rule);border-radius:6px;text-align:left;line-height:1.35;color:var(--ink)}
#lr .book:hover{border-color:var(--accent);background:var(--soft);text-decoration:none}
#lr .book span{color:var(--accent);font-size:14px;text-decoration:none;font-weight:650;white-space:nowrap}
#lr form{margin-top:25px}
#lr h2,#lr label{font-family:Georgia,serif;font-weight:700;font-size:19px;line-height:1.4;letter-spacing:-.3px}
#lr #count,#lr #privacy,#lr footer{font-size:14px;color:var(--gray)}
#lr textarea{display:block;width:100%;min-height:98px;margin:8px 0;padding:14px 16px;resize:vertical;color:var(--ink);background:white;border:1.5px solid var(--rule);border-radius:7px;box-shadow:0 3px 12px #2234570a;font-size:17px;line-height:1.48}
#lr textarea::placeholder{color:#596a80}
#lr #notice{font-weight:600;color:#982622}
#lr #notice:not(:empty){margin:5px 0}
#lr .primary{width:100%;background:var(--accent);border-radius:7px;box-shadow:0 4px 10px #16284616;padding:12px 20px;color:white;min-height:52px;font-size:17px;font-weight:650;margin-top:17px}
#lr .primary span{font-size:23px;line-height:1}
#lr .primary:hover{background:#57132c;text-decoration:none}
#lr .examples{margin-top:25px}
#lr .examples h2{font-size:16px;margin-bottom:4px}
#lr #ideas button:hover{background:var(--soft)}
#lr #ideas button{color:#69203c;width:100%;font-weight:500;text-align:left;justify-content:space-between;line-height:1.45;border-bottom:1px solid var(--rule);padding:9px 2px;font-size:15.5px}
#lr #ideas button::after{color:var(--accent);content:"↗";font-size:17px;flex-shrink:0}
#lr footer{margin-top:24px;text-align:center}
#lr #waiting{text-align:center;padding:90px 0;font-weight:650;font-size:21px}
#lr #waiting small{font-weight:400;display:block;color:var(--gray);margin-top:6px}
#lr #back{margin:12px 0}
#lr .label{font-size:13px;letter-spacing:1.2px;text-transform:uppercase;color:var(--accent);font-weight:700;margin:5px 0}
#lr #question{font-size:clamp(24px,3vw,31px);letter-spacing:-.6px;white-space:pre-wrap}
#lr #answer,#lr #sources{border-top:1px solid var(--rule);margin-top:22px;padding-top:20px}
#lr #claims{font-size:18px;line-height:1.68;max-width:72ch}
#lr #claims p,#lr li{margin:10px 0}
#lr ul{padding-left:22px;margin:12px 0}
#lr h3{font-size:17px;line-height:1.4;margin-top:18px}
#lr .cite{vertical-align:baseline;font-size:15px;display:inline-block;margin-left:5px;min-width:32px;min-height:29px;border-radius:5px;padding:1px 5px;background:#f7e3eb}
#lr .card{box-shadow:inset 0 3px #923c5a;background:var(--soft);border:1px solid var(--rule);border-radius:6px;padding:18px 20px;margin-top:12px;scroll-margin-top:52px}
#lr .card h3{margin:0}
#lr .where{color:var(--gray);font-size:15px;margin-top:4px}
#lr .actions{justify-content:flex-start;gap:12px;flex-wrap:wrap;margin-top:14px}
#lr .outline{border:1.5px solid var(--accent);border-radius:8px;padding:8px 16px;font-size:15px}
#lr .outline:hover{background:var(--soft);text-decoration:none}
#lr .quote{background:white;border-left:3px solid #923c5a;padding:14px 17px;margin-top:16px}
#lr .quote p{margin-top:6px;font:17px/1.75 Georgia,serif;white-space:pre-line}
#lr mark{background:#f7d1df;color:#391627}
#lr #another{margin-top:24px}
#lr .return{margin-top:10px;font-size:14px}
@media(max-width:680px){
 #lr{padding:2px 18px 14px}
 #lr header{min-height:62px}
 #lr .brand{font-size:clamp(22px,6.7vw,26px);gap:6px}
 #lr .brand svg{width:26px;height:26px}
 #lr nav{font-size:14px;gap:14px}
 #lr #home{padding-top:20px}
 #lr #home h1,#lr .scope{text-align:left}
 #lr .scope{margin:8px 0 15px;font-size:15px}
 #lr #books{grid-template-columns:1fr;gap:8px}
 #lr .book{flex-direction:row;align-items:center;padding:11px 12px;font-size:15px;gap:10px}
 #lr .book span{font-size:13px}
 #lr form{margin-top:18px}
 #lr #claims{font-size:17px}
 #lr .card{padding:14px}
 #lr .actions{gap:9px}
 #lr .outline{font-size:14px;padding:8px 11px}
 #lr .quote{padding:11px}
 #lr .quote p{font-size:16px}
 #lr .cite{min-width:36px;min-height:34px}
 #lr footer{text-align:left}
}
"""

JS = r"""
export default function mount({parentElement, data, setTriggerValue}) {
 const root=parentElement.querySelector('#lr')
 root.send=setTriggerValue
 if(root.receive){root.receive(data.last);return}
 const $=sel=>root.querySelector(sel)
 const el=(tag,text,cls='')=>{
   const node=document.createElement(tag)
   node.textContent=text
   if(cls)node.className=cls
   return node
 }
 const button=(label,fn,cls='')=>{
   const b=el('button',label,cls); b.type='button';b.onclick=fn;return b
 }
 const link=(label,url,cls)=>{
   const a=el('a',label,cls);a.href=url;a.target='_blank';a.rel='noopener noreferrer';return a
 }
 const q=$('#q'),guide=$('#guide')
 let seen='',busy=false,last=null,selected=null
 const panels={
   how:['How it works','Ask in English about one of the three Acts. We look for relevant passages and use Groq to explain them in plain English.','Choose a number next to an answer to read the original words. If the documents don’t support an answer, we’ll say so.', 'Build ID · '+data.build],
   help:['Help','Ask one question at a time. Choose an example to fill the box, then select Ask Question. Leave out names, phone numbers and other personal details.','View PDF opens India Code in a new tab. If it opens on the cover, go to the PDF page shown on the source card.']
 }
 function panel(which){
   selected=which===selected?null:which
   guide.hidden=!selected;guide.replaceChildren()
   for(const key of Object.keys(panels))$('#'+key).setAttribute('aria-expanded',String(key===selected))
   if(selected)panels[selected].forEach((s,i)=>guide.append(el(i?'p':'strong',s)))
 }
 for(const key of Object.keys(panels))$('#'+key).onclick=()=>panel(key)
 root.addEventListener('keydown',e=>{if(e.key==='Escape'&&selected){$('#'+selected).focus();panel(null)}})
 function show(page){
   for(const name of ['home','reading','waiting'])$('#'+name).hidden=page!==name
   panel(null)
   root.scrollIntoView({block:'start'})
 }
 for(const book of data.books){
   const a=link('',book.url,'book')
   a.append(el('strong',book.name),el('span','View PDF ↗'))
   a.setAttribute('aria-label','View PDF for '+book.name+' in a new tab')
   $('#books').append(a)
 }
 function edit(value){
   q.value=value;q.oninput();q.focus();q.setSelectionRange(q.value.length,q.value.length)
 }
 q.oninput=()=>{$('#count').textContent=q.value.length+' / 500';$('#notice').textContent='';q.removeAttribute('aria-invalid')}
 q.onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();$('#ask').requestSubmit()}}
 for(const value of data.examples)$('#ideas').append(button(value,()=>edit(value)))
 $('#back').onclick=()=>{show('home');edit(last.question)}
 $('#another').onclick=()=>{show('home');edit('')}
 $('#retry').onclick=()=>ask(last.question)
 $('#ask').onsubmit=e=>{e.preventDefault();ask(q.value.trim())}
 function ask(question){
   if(busy)return
   if(!question||question.length>500){
     $('#notice').textContent='Enter a question of up to 500 characters.'
     q.setAttribute('aria-invalid','true');q.focus();return
   }
   busy=true;show('waiting');$('#waiting').focus({preventScroll:true})
   const id=Date.now().toString(36)+'-'+Math.random().toString(36).slice(2)
   root.send('request',{id,question})
 }
 function card(c,i){
   const box=el('article','','card'),actions=el('div','','actions'),quote=el('div','','quote')
   const name='['+i+'] '+c.act
   box.id='source-'+i
   box.append(el('h3',name),el('p','Section '+c.section+' · PDF '+(c.page.includes('–')?'pages ':'page ')+c.page,'where'))
   const toggle=button('',()=>expand(quote.hidden),'outline')
   const pdf=link('View PDF ↗',c.url,'outline')
   pdf.setAttribute('aria-label','View PDF for '+name+', page '+c.page+' in a new tab')
   actions.append(toggle,pdf)
   quote.id='quote-'+i; toggle.setAttribute('aria-controls',quote.id)
   const words=el('p','')
   // Highlight the exact source excerpt. Never insert model or user content as HTML.
   words.append(el('mark',c.quote))
   quote.append(el('strong','Original legal text'),words)
   let origin=null
   const back=button('↑ Back to answer',()=>{const target=origin||$('#question');target.focus();target.scrollIntoView({block:'center'})},'return')
   quote.append(back)
   box.append(actions,quote)
   $('#cards').append(box)
   function expand(open){
     toggle.textContent=open?'Hide quoted text ▴':'Show quoted text ▾'
     toggle.setAttribute('aria-expanded',String(open));quote.hidden=!open
   }
   expand(false)
   return trigger=>{
     origin=trigger;expand(true);toggle.focus({preventScroll:true});box.scrollIntoView({block:'start'})
   }
 }
 function render(reply){
   last=reply;busy=false
   if(reply.status==='invalid'){show('home');edit('');$('#notice').textContent='Please enter a question.';return}
   const ok=reply.status==='answered',service=reply.status==='service_error'
   $('#question').textContent=reply.question
   $('#sources').hidden=!reply.cards.length
   $('#sourceTitle').textContent=ok?'Sources':'Matching passages'
   $('#retry').hidden=!service&&reply.status!=='app_error'
   const body=$('#claims')
   body.replaceChildren();$('#cards').replaceChildren()
   const open=reply.cards.map((c,i)=>card(c,i+1))
   $('#heading').textContent=ok?'Answer':service||reply.status==='app_error'?'Answer unavailable':'Not enough information'
   if(ok){
     const list=reply.claims.length>2?el('ul',''):null
     reply.claims.forEach((line,index)=>{
       const item=el(list&&index?'li':'p',line.text)
       for(const i of line.links){
         const cite=button('['+i+']',()=>open[i-1](cite),'cite')
         cite.setAttribute('aria-label','Read source '+i+' for this sentence')
         cite.setAttribute('aria-controls','quote-'+i)
         item.append(cite)
       }
       if(list&&index)list.append(item);else body.append(item)
     })
     if(list)body.append(list)
     if(reply.follow)body.append(el('h3',reply.follow.heading),el('p',reply.follow.text))
   }else if(service){
     const hint=reply.reason==='RateLimitError'?'The answer service is busy. Please try again later.':'The answer service is unavailable. Please try again later.'
     body.append(el('p',hint))
     if(open.length)body.append(el('p','You can still read the passages below. They may not answer your question.'))
   }else if(reply.status==='app_error'){
     body.append(el('p','We couldn’t search the documents. Please try again.'))
   }else{
     body.append(el('p',"I couldn't find enough support in these documents."),el('p','Try asking about one specific rule in the three Acts.'))
   }
   show('reading');$('#question').focus({preventScroll:true})
 }
 root.receive=reply=>{if(reply&&reply.id!==seen){seen=reply.id;render(reply)}}
 root.receive(data.last)
}
"""

if __name__ == "__main__":
    if "--check" in sys.argv:
        self_test()
    elif "--summary" in sys.argv:
        summary()
    else:
        main()
