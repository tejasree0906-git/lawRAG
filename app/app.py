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
    digest = hashlib.sha256()
    for path in (Path(__file__), Path(__file__).parent / "art/eclipse.png",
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
            result = backend.answer_question(question, retrieve=lookup, client=client)
            attempts += result["attempts"]
            if result["status"] != "service_error" or result["reason"] not in TEMPORARY:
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
        "k": 5, "retrieval": "R02", "threshold": result.get("threshold"),
        "requested_model": model, "response_model": result.get("model"),
        "attempts": result["attempts"],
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


# 4. Prepare each cited answer and its evidence for the reader.
from base64 import b64encode



def pdf_url(act, page=1):
    return f"https://indiacode.gov.in/server/api/core/bitstreams/{ACTS[act]}/content#page={int(page)}"


def appearance():
    """Only the artwork is shared across users."""
    image = Path(__file__).parent / "art" / "eclipse.png"
    return "data:image/png;base64," + b64encode(image.read_bytes()).decode("ascii")


def present(question, result, ticket):
    """Use metadata from our local index for each citation and PDF link."""
    rows = {row["chunk_id"]: row for row in result["passages"]}
    cards = []
    if result["status"] == "answered":
        points = result["citations"]
    elif result["status"] == "service_error":
        points = [{"chunk_id": key, "tag": f"[S{i}]"} for i, key in enumerate(rows, 1)]
    else:
        points = []
    for point in points:
        row = rows[point["chunk_id"]]
        act, page = row["act"], int(row["start_page"])
        text = " ".join(row["text"].split())
        quote = " ".join(point.get("quote", "").split())
        cards.append({
            "tag": point["tag"], "claim": point.get("claim", ""),
            "act": act, "page": page, "section": ", ".join(row["sections"]),
            "text": text, "quote": quote if quote in text else "",
            "url": pdf_url(act, page) if act in ACTS else "",
        })
    return {
        "id": ticket, "question": question, "status": result["status"],
        "reason": result["reason"], "cards": cards, "calls": result["attempts"],
        "time": f"{result['elapsed']:.1f} s", "logged": result["logged"],
    }


def screen_data(art, last=None):
    library = [{"name": act, "url": pdf_url(act), "short": code, "count": count}
               for act, code, count in zip(ACTS, ("IT", "RTI", "CP"), (109, 31, 107), strict=True)]
    return {"art": art, "books": library, "examples": EXAMPLES, "build": BUILD, "last": last}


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

    st.set_page_config(page_title="LawRAG | Eclipse", page_icon="⚖️",
                       layout="wide", initial_sidebar_state="collapsed")
    st.html("""<style>
       [data-testid="stMainBlockContainer"] {padding:0;max-width:none}
       [data-testid="stHeader"] {background:transparent;height:2.4rem}
       [data-testid="stAppViewContainer"] {background:#050916}
       [data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] {gap:0}
    </style>""")
    reader = st.components.v2.component("lawrag_reader", html=HTML, css=CSS, js=JS)
    get_art = st.cache_resource(show_spinner=False)(appearance)
    reader(key="reader", data=screen_data(get_art(), st.session_state.get("last")),
           on_request_change=lambda: submit(st.session_state))


# 5. The reader, stored here so the project needs just one Python file.
HTML = r"""
<div id="lr" class="lr">
 <main>
  <header>
   <div class="brand lr"><div class="logo"><svg viewBox="0 0 52 50" aria-hidden="true">
    <path d="M26 5V41M13 44H39M19 40H33"/>
    <g class="beam"><path d="M6 14Q18 13 26 9Q34 13 46 14"/>
     <g class="pan a"><path d="M8 14L1 30H15L8 14M1 30Q8 41 15 30"/></g>
     <g class="pan b"><path d="M44 14L37 30H51L44 14M37 30Q44 41 51 30"/></g>
    </g><circle cx="26" cy="8" r="3"/>
   </svg>LawRAG</div><span class="edition">Indian law library</span></div>
   <button id="help" aria-controls="guide" aria-expanded="false">How it works
    <svg viewBox="0 0 20 20" aria-hidden="true"><path d="M5 8l5 5 5-5"/></svg>
   </button>
  </header>
  <section id="guide" aria-label="How LawRAG works" hidden>
    <p><strong>Ask in English.</strong> Type a question or pick an example below. You can edit it before you press Ask LawRAG.</p>
    <p><strong>Check the source.</strong> Select a section under the answer to see the exact words of the law. Open the PDF for more context.</p>
    <p><strong>Know the limits.</strong> LawRAG searches only the three Acts listed below. If it can’t find enough support, it will say so.</p>
  </section>
  <section class="lr hero eclipse">
   <div class="intro">
    <h1 class="title"><span>Ask the law.</span><br> <em>See the proof.</em></h1>
    <div class="subtitle">Get an answer in plain English and read the exact passage it comes from.</div></div>
   <div class="illustration" aria-hidden="true"><img class="art" alt=""></div>
   <div class="light"></div><canvas aria-hidden="true"></canvas>
  </section>
  <section class="desk" aria-label="Ask a question">
    <form id="ask"><div class="askline"><svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="10" cy="10" r="6.7"/><path d="M15 15l6 6"/></svg>
      <textarea id="q" aria-label="Your question about Indian law" aria-describedby="privacy" rows="1" maxlength="500" placeholder="Type your question in English…"></textarea>
      <button id="clear" aria-label="Clear question" type="button" hidden>×</button></div>
      <button class="primary">Ask LawRAG</button></form>
    <div class="ideas"><small>Try an example</small></div>
    <div id="notice" role="status"></div>
    <div class="terms" id="privacy">
     <strong>Leave out personal details like names and phone numbers.</strong>
     <span>If we find a close match, we send your question and up to five passages from the law to Groq, an external AI service that drafts the answer.</span>
    </div>
  </section>
  <section id="pending" hidden role="status"><div class="scan"></div>Checking the Acts… <span> The first question may take a moment.</span></section>
  <section id="result" hidden aria-live="polite" tabindex="-1">
    <div class="line"><div class="eyebrow" id="state"></div><button id="reset">＋ New question</button></div>
    <div class="spread">
     <article><h2></h2><div id="claims"></div><div class="actions"><button id="copy">Copy with sources</button><button id="pin">☆ Save in tab</button></div><small id="meta"></small></article>
     <aside tabindex="-1"><div class="line"><div class="eyebrow">Source passage</div><button id="expand" aria-expanded="false">Expand source</button></div>
      <div class="tabs"></div><h3></h3><div class="where"></div>
      <div class="paper"></div><div class="line"><button id="context">Show full passage</button><a id="pdf" target="_blank" rel="noopener noreferrer">Open PDF ↗</a></div>
     </aside>
    </div>
  </section>
  <section class="saved" hidden><div class="line"><div class="eyebrow">Saved in this tab</div><button id="forget">Clear saved</button></div><div id="saveditems"></div></section>
  <section class="library" aria-label="Source library"><div class="line"><div class="eyebrow">Source library</div><small>3 Indian Acts · 111 pages</small></div>
   <div id="books" class="shelf"></div><div id="shelf" hidden><strong></strong><span></span><a target="_blank" rel="noopener noreferrer">Read official PDF ↗</a></div>
  </section>
  <footer><small>For general information only. This is not legal advice.</small>
   <small id="build"></small>
   <button id="motion" role="switch" aria-checked="true" aria-label="Animations">Animations <span class="switch" aria-hidden="true"></span><span class="setting" aria-hidden="true">On</span></button>
  </footer>
 </main>
</div>

"""

CSS = r"""
#lr{--paper:#060a19;--ink:#f2f5ff;--muted:#b2bfd5;--violet:#88e4fa;--edge:#303b58;--panel:#0e172c;--field:#141e36;--action:#9be7fd;--onaction:#081124;--wash:#17233e;--mark:#84deef;--marked:#0b1938;--glow:#11193e}
.lr {font:16px/1.5 "Segoe UI",system-ui,sans-serif;color:var(--ink);overflow-wrap:anywhere}
.lr * {box-sizing:border-box}
.lr .eyebrow {font:700 11px/1.4 "Segoe UI",sans-serif;letter-spacing:.17em;text-transform:uppercase;color:var(--violet)}
.lr a {color:var(--violet);text-decoration:none}
.lr a:hover {text-decoration:underline}
.lr :is(summary,a):focus-visible {
 outline:3px solid var(--violet);outline-offset:4px}
.lr.brand {display:flex;align-items:center;gap:21px}
.lr .logo {font:bold 30px/1 Georgia,serif;letter-spacing:-1.3px;display:flex;align-items:center;gap:11px}

.lr .edition {font-size:13px;color:var(--muted);padding-left:18px;border-left:1px solid var(--edge)}
.lr.hero{position:relative;isolation:isolate;display:grid;grid-template-columns:47% 53%;overflow:hidden;
 background:#020618;border:1px solid var(--edge);border-radius:18px}
.intro{align-self:center;z-index:1;padding:36px 0 36px clamp(26px,4.5vw,58px)}
.title{font:660 clamp(43px,5vw,64px)/1.06 "Segoe UI",sans-serif;letter-spacing:-.055em;margin:0 0 16px;color:var(--ink)}
.title em{font-style:normal;background:linear-gradient(105deg,#83f2fa,#beb2ff);color:transparent;background-clip:text}
.subtitle{max-width:360px;font-size:clamp(15px,1.4vw,18px);line-height:1.5;color:#d2dcef}
.illustration{position:relative;min-height:clamp(242px,26vw,320px);overflow:hidden;mask-image:linear-gradient(90deg,transparent,#000 30%)}
.art{position:absolute;right:0;top:0;width:100%;height:100%;object-fit:cover;object-position:right center}
.lr .shelf {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-top:12px}
.lr .book {display:flex;align-items:center;gap:12px;padding:15px 13px;border:1px solid var(--edge);border-radius:14px;
 background:var(--panel);color:var(--ink);font-size:14px;font-weight:600}
.lr .book b {border-radius:3px 6px 6px 3px;border-left:4px solid #0002;box-shadow:inset 0 -4px #ffffff35;
 display:grid;place-items:center;flex:none;width:40px;height:50px;background:#594c92;color:white;font:16px Georgia}
.lr .book:nth-child(2) b {background:#286961}
.lr .book:nth-child(3) b {background:#994f48}
.lr .book small {display:block;font-size:12px;color:var(--muted);font-weight:400;margin-top:3px}

#lr{background:radial-gradient(ellipse 80% 60% at 12% 0,var(--glow),transparent),var(--paper);min-height:100vh;--r:19px;--x:78%;--y:50%;color-scheme:dark}
[hidden]{display:none!important}
main{max-width:1170px;margin:auto;padding:44px 25px 24px}
header,.line,.ideas,.actions,.tabs,footer,#shelf{display:flex;align-items:center;gap:10px}
header,.line,footer{justify-content:space-between}
header{margin:5px 0 18px}
.lr.brand{flex:1}
svg{width:24px;fill:none;stroke:var(--violet);stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round;flex:none}
.logo svg{width:46px;overflow:visible}
.beam{transform-origin:26px 10px;transform:rotate(var(--tilt,0deg))}
.pan{transform:rotate(calc(0deg - var(--tilt,0deg)))}
.a{transform-origin:8px 14px}.b{transform-origin:44px 14px}
.beam,.pan{transition:transform .36s cubic-bezier(.25,.9,.38,1.38)}
small,.terms{color:var(--muted);font-size:13px}
button,a,textarea{font:inherit;color:inherit}
button,a{cursor:pointer;border:1px solid transparent;border-radius:24px;padding:7px 13px;background:transparent;font-size:14px;min-height:38px;color:var(--violet);position:relative;text-decoration:none;transition:transform .22s,background-color .25s,border-color .25s,box-shadow .25s}
button:hover,a:hover{background:var(--wash);transform:translateY(-2px);border-color:var(--edge)}
button:active,a:active{transform:scale(.95)}
button:disabled{opacity:.65;cursor:progress}
button:focus-visible,.askline:focus-within,aside:focus-visible{outline:3px solid var(--violet);outline-offset:3px}
button[aria-pressed=true],button.active{color:var(--violet);background:var(--wash);border-color:var(--violet)}
#help,#motion{display:flex;align-items:center;gap:8px;min-height:42px}
#help{color:var(--ink);border-color:var(--edge);background:var(--panel);font-weight:500}
#help svg{width:16px;transition:transform .2s}
#help[aria-expanded=true] svg{transform:rotate(180deg)}
#help:is(:hover,[aria-expanded=true]){border-color:var(--violet)}
#guide{background:var(--panel);padding:18px 22px;border-radius:14px;margin-bottom:18px;border:1px solid var(--edge);color:var(--muted);font-size:15px}
#guide p{margin:0}#guide p+p{margin-top:9px}
#guide strong{color:var(--ink);font-weight:600}
#clear{padding:0;flex:none}
#motion{font-size:13px;color:var(--muted);padding:6px 9px}
.switch{display:flex;align-items:center;width:32px;height:18px;border-radius:12px;padding:3px;background:#53627b}
.switch::before{content:"";background:white;width:12px;height:12px;border-radius:50%}
#motion[aria-checked=true] .switch{background:var(--violet);justify-content:flex-end}
#motion[aria-checked=true] .switch::before{background:#0d1830}
.setting{min-width:20px;text-align:left}
#build{margin-left:auto}
#lr.paused #help[aria-expanded=true] svg{transform:rotate(180deg)!important}
.light,canvas{position:absolute;inset:0;pointer-events:none;width:100%;height:100%}
.light{background:radial-gradient(circle 170px at var(--x) var(--y),color-mix(in srgb,var(--violet) 18%,transparent),transparent);mix-blend-mode:screen}
.intro{pointer-events:none}
.lr.eclipse .title em{background-size:170%;animation:flow 6s ease-in-out infinite alternate}

.desk{position:relative;background:var(--panel);border:1px solid var(--edge);width:100%;margin:20px 0 0;padding:20px 22px 16px;box-shadow:0 16px 42px -14px #10173930;border-radius:var(--r)}
.desk:focus-within{border-color:var(--violet);box-shadow:0 8px 44px -20px color-mix(in srgb,var(--violet) 46%,transparent)}
form{display:grid;grid-template-columns:1fr 186px;gap:12px}
.askline{display:flex;border:1px solid var(--edge);background:var(--field);align-items:center;border-radius:min(13px,var(--r));padding:6px 13px;gap:10px;min-height:56px}
textarea{flex:1;min-width:0;width:100%;padding:7px 0;border:0;outline:none;background:none;resize:none;line-height:1.5;max-height:145px}
textarea::placeholder{color:var(--muted)}
#clear{font-size:21px;width:32px;height:32px;min-height:32px;border:none}
.primary{background:var(--action);color:var(--onaction);border-radius:min(13px,var(--r));font-weight:650;font-size:16px;min-height:52px}
.primary:hover{background:var(--action);box-shadow:0 4px 28px -9px var(--action)}

.ideas{margin:13px 0 10px;flex-wrap:wrap;gap:8px}
.ideas button,.actions button,.tabs button{border-color:var(--edge);padding:5px 13px}
.terms{font-size:13px;line-height:1.55;margin-top:14px}.terms strong{font-weight:500;color:#d6e2f5;display:block}
#notice:not(:empty){margin:8px 0;color:var(--violet)}
#pending,#result,.library,.saved{margin-top:28px}
#pending{background:var(--panel);padding:22px;border-radius:var(--r);position:relative;overflow:hidden}
.scan{width:40%;height:2px;position:absolute;top:0;left:0;background:linear-gradient(90deg,transparent,var(--violet),transparent);animation:scan 1.65s ease-in-out infinite}
#pending span{color:var(--muted)}
#result{scroll-margin:68px;outline:none}
#result>.line,.library>.line,.saved>.line{margin-bottom:12px}
.spread{display:grid;gap:16px;grid-template-columns:.88fr 1.12fr;align-items:start}
article,aside{border:1px solid var(--edge);background:var(--panel);padding:24px;border-radius:var(--r);min-width:0;scroll-margin:65px}
.single article,.focused aside{grid-column:1/-1}
.focused article{display:none}
h2,h3{color:var(--ink);padding:0;margin:0}
h2{font:normal clamp(23px,2.3vw,30px)/1.25 Georgia,serif;letter-spacing:-.03em}
h3{font:normal 23px/1.32 Georgia,serif;letter-spacing:-.02em}
#claims p{font-size:17px;line-height:1.7;margin:16px 0}
.cite{display:inline-flex;gap:7px;padding:4px 10px;min-height:32px;margin:6px 0 0;border-color:var(--edge);font-weight:600}
.cite.active{background:var(--wash);border-color:var(--violet)}
.actions,.tabs{flex-wrap:wrap;margin:16px 0}
#meta{display:block;border-top:1px solid var(--edge);padding-top:14px;margin-top:18px}
aside{background:linear-gradient(150deg,var(--panel),var(--field))}
aside .line{flex-wrap:wrap}
.where{color:var(--violet);font-weight:600;font-size:14px;margin:6px 0 15px}
.paper{background:var(--wash);border-left:2px solid var(--violet);padding:18px;font:18px/1.77 Georgia,serif;border-radius:0 10px 10px 0;margin-bottom:14px}
.focused .paper{font-size:clamp(19px,2vw,24px);max-width:72ch;margin:24px auto}
.lr mark{background:linear-gradient(90deg,var(--mark) 50%,transparent 50%) 0% 0% / 200% 100%;color:var(--marked);padding:2px 0;box-decoration-break:clone;-webkit-box-decoration-break:clone}
#books{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;perspective:1300px}
.book{transform-style:preserve-3d;text-align:left;line-height:1.45;width:100%}
.lr .book b{transform-origin:left center;transition:transform .45s}
#lr .book b{background:linear-gradient(120deg,#1b3865,#1a2440);color:#aceaff;border:1px solid #335787}
.book:is(:hover,[aria-expanded=true]) b{transform:perspective(100px) rotateY(-32deg) translateY(-4px)}
.book[aria-expanded=true]{border-color:var(--violet)}
#shelf{padding:15px;background:var(--panel);border-radius:var(--r);margin-top:10px;flex-wrap:wrap}
#shelf span{font-size:14px;color:var(--muted)}
#shelf a{margin-left:auto}
#saveditems button{text-align:left;margin:3px;border-color:var(--edge)}
footer{margin-top:24px;border-top:1px solid var(--edge);padding-top:14px;flex-wrap:wrap}
footer small{font-size:12px}
#lr.reading .hero,#lr.reading .ideas{display:none}
#lr.reading .desk{margin:0;width:100%}
#lr.reading .terms{margin-top:10px}
@keyframes flow{to{background-position:100% 50%}}
@keyframes scan{0%{transform:translateX(-100%)}100%{transform:translateX(260%)}}
#lr.paused *,#lr.paused *::before{transition:none!important;animation:none!important;transform:none!important}
@media(max-width:900px){
 main{padding:42px 18px 20px}.lr .edition{display:none}
 #books{grid-template-columns:1fr}.book{padding:10px 14px}.book b{height:44px;width:36px}
 .desk{padding:16px}.spread{grid-template-columns:1fr}article,aside{padding:20px}
 form{grid-template-columns:1fr 148px}
}
@media(max-width:700px){
 main{padding:43px 14px 16px}header{gap:6px;margin-bottom:14px}
 .lr .logo{font-size:25px;gap:7px}.logo svg{width:34px}
 #help{font-size:13px;gap:4px;padding:5px 10px}
 #guide{padding:14px;font-size:14px}
 .lr.hero{grid-template-columns:1fr}
 .intro{padding:22px 20px 8px;text-align:center;justify-self:center}
 .title{font-size:clamp(34px,9.4vw,43px);margin-bottom:10px}
 .subtitle{font-size:14px;max-width:335px}
 .illustration{min-height:clamp(146px,43vw,200px);mask-image:linear-gradient(transparent,#000 13%)}
 .art{object-fit:contain;object-position:63% center}
 .desk{width:100%;padding:14px;margin-top:14px}
 #build{margin-left:0}footer{gap:5px 12px}footer small:first-child{flex-basis:100%}
 .lr .eyebrow{letter-spacing:.1em}.library small{font-size:12px}
 form{grid-template-columns:1fr;gap:9px}.askline{min-height:50px;gap:5px;padding:5px 8px}
 .ideas{gap:6px}.ideas button{font-size:13px;padding:6px 10px}.ideas small{width:100%}
 button,.ideas button,.tabs button,.actions button,a{min-height:42px}
 .library>.line{flex-wrap:wrap;gap:4px}
 .paper{font-size:17px;padding:14px}
 .line{gap:6px}aside .line button,aside .line a{padding:6px 8px}.terms{font-size:12px}
}
@media(prefers-reduced-motion:reduce){#lr *{transition:none!important;animation:none!important}}

"""

JS = r"""
export default function mount({parentElement, data, setTriggerValue}) {
 const root=parentElement.querySelector('#lr')
 const $=selector=>root.querySelector(selector), all=selector=>[...root.querySelectorAll(selector)]
 const text=(node,value)=>{node.textContent=value;return node}
 const make=(tag,value)=>text(document.createElement(tag),value)
 const button=(label,fn)=>{const b=make("button",label);b.type="button";b.onclick=fn;return b}
 // Streamlit reruns Python on a submitted question. Keep gestures and bookmarks local.
 if(root.receive){root.send=setTriggerValue;root.receive(data.last);return}
 root.send=setTriggerValue
 const hero=$('.hero'),q=$('#q'),pending=$('#pending'),result=$('#result'),shelf=$('#shelf')
 const reduced=matchMedia('(prefers-reduced-motion: reduce)')
 let paused=reduced.matches,last=null,seen='',saved=[],index=0,context=false,focused=false,busy=false
 const animate=(node,frames,duration=350)=>{
   if(paused||!node.animate)return
   return node.animate(frames,{duration,easing:'cubic-bezier(.19,.8,.26,1)'})
 }
 const enter=node=>animate(node,[{opacity:0,transform:'translateY(12px)'},{opacity:1,transform:'none'}])
 const reveal=node=>{node.focus({preventScroll:true});node.scrollIntoView({block:'nearest',behavior:paused?'instant':'smooth'})}
 $('.art').src=data.art
 enter($('.intro'))
 animate($('.art'),[{opacity:.25},{opacity:1}],580)
 text($('#build'),data.preview?'Offline preview · Saved examples':'Build '+data.build)
 if(data.preview)text($('.terms'),'Offline preview. Choose an example to see the source. No question leaves this page.')
 const help=$('#help'),guide=$('#guide')
 function showHelp(open){
   guide.hidden=!open;help.setAttribute('aria-expanded',open)
   if(open)enter(guide)
 }
 help.onclick=()=>showHelp(guide.hidden)
 // The scales respond to the pointer. A quiet sky draws nearby constellations.
 const canvas=$('canvas'),ctx=canvas.getContext('2d')
 let W=0,H=0,points=[],pointer=null,bursts=[],frame=0,prev=0,visible=true
 function resize(){
   W=hero.clientWidth;H=hero.clientHeight
   const ratio=Math.min(devicePixelRatio||1,2)
   canvas.width=W*ratio;canvas.height=H*ratio;ctx.setTransform(ratio,0,0,ratio,0,0)
   points=Array.from({length:W>620?58:27},(_,i)=>({x:((i*71.67)%100)*W/100,y:((i*23.17+15)%100)*H/100,r:i%11===0?2.3:.9,seed:i*3.2}))
   run()
 }
 function draw(t){
   frame=0
   if(!root.isConnected||paused||!visible||!W||!H||document.hidden)return
   frame=requestAnimationFrame(draw)
   if(t-prev<31)return
   prev=t;ctx.clearRect(0,0,W,H)
   ctx.strokeStyle=ctx.fillStyle='#a7ecff'
   for(const p of points){
     let x=p.x+Math.sin(p.seed+t*.0006)*6,y=p.y+Math.cos(p.seed+t*.00032)*11
     const d=pointer?Math.hypot(x-pointer.x,y-pointer.y):9999
     if(d<125){
       ctx.globalAlpha=(1-d/125)*.62;ctx.lineWidth=.9;ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(pointer.x,pointer.y);ctx.stroke()
     }
     ctx.globalAlpha=(.38+.29*Math.sin(p.seed+t*.0013))*(x<W*.46?.36:1)
     const r=p.r+(d<86?1:0)
     ctx.beginPath();ctx.moveTo(x-r,y);ctx.lineTo(x,y-r*1.8);ctx.lineTo(x+r,y);ctx.lineTo(x,y+r*1.8);ctx.fill()
   }
   bursts=bursts.filter(b=>t-b.start<860)
   for(const b of bursts){
     let f=Math.max(0,(t-b.start)/860)
     ctx.globalAlpha=(1-f)*.85
     for(let n=0;n<17;n++){
       const a=n*2.4,d=(18+n*4)*Math.sqrt(f)
       ctx.beginPath();ctx.arc(b.x+Math.cos(a)*d,b.y+Math.sin(a)*d+26*f*f,2*(1-f),0,7);ctx.fill()
     }
   }
   ctx.globalAlpha=1
 }
 function run(){if(!frame&&!paused&&visible&&W&&H&&!document.hidden)frame=requestAnimationFrame(draw)}
 const ro=new ResizeObserver(resize);ro.observe(hero)
 const io=new IntersectionObserver(entries=>{visible=entries[0].isIntersecting;run()});io.observe(hero)
 function motion(){
   root.classList.toggle('paused',paused)
   $('#motion').setAttribute('aria-checked',!paused)
   text($('.setting'),paused?'Off':'On')
   if(paused){root.getAnimations?.({subtree:true}).forEach(a=>a.cancel());ctx.clearRect(0,0,W,H);pointer=null;bursts=[];root.style.setProperty('--tilt','0deg')}
   else run()
 }
 $('#motion').onclick=()=>{paused=!paused;motion()}
 motion();resize()
 hero.onpointermove=e=>{
   if(paused||!W)return
   const rect=hero.getBoundingClientRect();pointer={x:e.clientX-rect.left,y:e.clientY-rect.top}
   root.style.setProperty('--tilt',((pointer.x/W-.5)*20)+'deg')
   root.style.setProperty('--x',pointer.x+'px');root.style.setProperty('--y',pointer.y+'px')
 }
 hero.onpointerdown=e=>{if(paused)return;hero.onpointermove(e);if(pointer)bursts=[...bursts.slice(-4),{...pointer,start:performance.now()}]}
 hero.onpointerleave=()=>{pointer=null;root.style.setProperty('--tilt','0deg');root.style.setProperty('--x','78%');root.style.setProperty('--y','50%')}
 const resume=()=>{if(!root.isConnected){ro.disconnect();io.disconnect();document.removeEventListener('visibilitychange',resume)}else run()}
 document.addEventListener('visibilitychange',resume)
 // Open the library without changing what search covers.
 data.books.forEach(book=>{
   const b=button('',()=>{
     const close=b.getAttribute('aria-expanded')==='true'
     all('.book').forEach(n=>n.setAttribute('aria-expanded',n===b&&!close))
     shelf.hidden=close;if(close)return
     text($('#shelf strong'),book.name);text($('#shelf span'),book.count+' sections')
     $('#shelf a').href=book.url;enter(shelf);shelf.scrollIntoView({block:'nearest',behavior:paused?'instant':'smooth'})
   })
   b.className='book';b.setAttribute('aria-expanded','false');b.setAttribute('aria-controls','shelf')
   const [title,year]=book.name.split(', '),span=make('span',title);span.append(make('small',year+' · '+book.count+' sections'))
   b.append(make('b',book.short),span);$('#books').append(b)
 })
 function resizeInput(){
   q.style.height='auto';q.style.height=(q.scrollHeight+1)+'px';$('#clear').hidden=!q.value||busy
   all('.ideas button').forEach(b=>b.classList.toggle('active',q.value===data.examples[b.textContent]))
 }
 function reset(value=''){
   if(busy)return
   root.classList.remove('reading');last=null;result.hidden=true;showHelp(false)
   q.value=value;resizeInput();text($('#notice'),'');q.focus()
 }
 q.oninput=()=>{resizeInput();text($('#notice'),'')}
 q.onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();$('#ask').requestSubmit()}}
 $('#clear').onclick=$('#reset').onclick=()=>reset()
 for(const [label,value] of Object.entries(data.examples))$('.ideas').append(button(label,()=>reset(value)))

 function lock(on){
   busy=on;pending.hidden=!on;q.readOnly=on
   for(const b of all('.primary,.ideas button,#saveditems button'))b.disabled=on
   resizeInput()
 }
 $('#ask').onsubmit=e=>{
   e.preventDefault()
   if(busy)return
   const question=q.value.trim()
   if(!question||question.length>500){text($('#notice'),'Enter a question with 1 to 500 characters.');q.focus();return}
   if(data.preview&&!Object.hasOwn(data.examplesByQuestion,question)){
     text($('#notice'),'Choose one of the three examples in this offline preview.');return
   }
   showHelp(false);text($('#notice'),'');result.hidden=true;lock(true)
   const id=Date.now().toString(36)+'-'+Math.random().toString(36).slice(2)
   if(data.preview)setTimeout(()=>render(data.examplesByQuestion[question]),paused?0:620)
   else root.send('request',{id,question})
 }
 function focusMode(on){
   focused=on;$('.spread').classList.toggle('focused',on)
   text($('#expand'),on?'Back to answer':'Expand source');$('#expand').setAttribute('aria-expanded',on)
 }
 $('#expand').onclick=()=>{focusMode(!focused);enter($('aside'));reveal(focused?$('aside'):result)}
 root.onkeydown=e=>{
   if(e.key!=='Escape')return
   if(!guide.hidden){showHelp(false);help.focus()}
   else if(focused){focusMode(false);reveal(result)}
 }
 function source(i,jump=false,full=false){
   index=i;context=full
   const c=last.cards[i],paper=$('.paper')
   text($('aside h3'),c.act);text($('.where'),'Section '+c.section+' · PDF start page '+c.page)
   const a=$('#pdf');a.hidden=!c.url;if(c.url)a.href=c.url
   all('.cite,.tabs button').forEach(b=>{const match=Number(b.dataset.index)===i;b.classList.toggle('active',match);b.setAttribute('aria-pressed',match)})
   paper.replaceChildren()
   const start=c.quote?c.text.indexOf(c.quote):-1
   $('#context').hidden=start<0||c.quote===c.text;text($('#context'),full?'Show only quote':'Show full passage')
   if(start<0)text(paper,c.text)
   else{
     const mark=make('mark',c.quote)
     paper.append(full?c.text.slice(0,start):'',mark,full?c.text.slice(start+c.quote.length):'')
     animate(mark,[{backgroundPosition:'100% 0',color:'var(--ink)'},{backgroundPosition:'0% 0',color:'var(--marked)'}],660)
   }
   enter(paper);if(jump)reveal($('aside'))
 }
 $('#context').onclick=()=>source(index,false,!context)
 function savedList(){
   $('.saved').hidden=!saved.length;$('#saveditems').replaceChildren()
   for(const entry of saved)$('#saveditems').append(button(entry.question,()=>{if(!busy)render(entry)}))
   const pinned=last&&saved.some(s=>s.id===last.id)
   text($('#pin'),pinned?'★ Saved in tab':'☆ Save in tab');$('#pin').setAttribute('aria-pressed',!!pinned)
 }
 $('#pin').onclick=()=>{if(!last)return;saved=saved.some(s=>s.id===last.id)?saved.filter(s=>s.id!==last.id):[last,...saved];savedList();enter($('.saved'))}
 $('#forget').onclick=()=>{saved=[];savedList()}
 $('#copy').onclick=async()=>{
   const value=last.cards.map(c=>c.claim+' '+c.tag+'\n'+c.act+' · Section '+c.section+' · PDF p. '+c.page+'\n'+c.url).join('\n\n')
   try{await navigator.clipboard.writeText(value);text($('#copy'),'Copied ✓')}
   catch{const box=make('textarea','');box.value=value;box.readOnly=true;box.setAttribute('aria-label','Select and copy answer');$('#claims').append(box);box.select();text($('#copy'),'Select and copy')}
 }
 function render(reply){
   if(!reply)return
   lock(false)
   if(reply.status==='invalid'){text($('#notice'),'Enter a question with 1 to 500 characters.');return}
   last=reply;const {status,cards}=reply
   root.classList.add('reading');result.hidden=false;q.value=reply.question;resizeInput()
   focusMode(false);$('.spread').classList.toggle('single',!cards.length);$('aside').hidden=!cards.length
   text($('#state'),reply.excerpt?'Source excerpt':({answered:'Answer with sources',refused:'Insufficient evidence',service_error:'Answer service unavailable',app_error:'Search unavailable'})[status])
   text($('article h2'),reply.question);$('.tabs').replaceChildren();$('#claims').replaceChildren()
   $('.actions').hidden=status!=='answered'||!!reply.excerpt;text($('#copy'),'Copy with sources')
   if(status==='refused')$('#claims').append(make('p',"I couldn't find enough support in these documents."),make('small',reply.calls?'Related text was found, but it did not support a checked answer.':'Try asking about one of the three Acts below.'))
   if(status==='service_error')$('#claims').append(make('p',(['missing_api_key','AuthenticationError','PermissionDeniedError'].includes(reply.reason)?'The AI service is unavailable.':'Please try again later.')+' You can still read the matching passages.'))
   if(status==='app_error')$('#claims').append(make('p','Check the search index and model, then try again.'))
   cards.forEach((c,i)=>{
     const b=button(c.tag+' · Section '+c.section+' ↗',()=>source(i,true));b.className='cite';b.dataset.index=i
     const p=make('p',c.claim);if(c.claim)p.append(document.createElement('br'));p.append(b);$('#claims').append(p)
     if(cards.length>1){
       const tab=button(c.tag+' · Section '+c.section,()=>source(i));tab.dataset.index=i;$('.tabs').append(tab)
     }
   })
   text($('#meta'),(data.preview?reply.time:reply.time+' · '+reply.calls+' AI request'+(reply.calls===1?'':'s'))+(reply.logged?'':' · Local log unavailable'))
   if(cards.length)source(0)
   savedList();enter(result);reveal(result)
 }
 root.receive=reply=>{if(reply&&reply.id!==seen){seen=reply.id;render(reply)}}
 root.receive(data.last)
 resizeInput()
}

"""

if __name__ == "__main__":
    if "--check" in sys.argv:
        self_test()
    elif "--summary" in sys.argv:
        summary()
    else:
        main()
