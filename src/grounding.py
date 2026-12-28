"""Select context from the local section index. No question bank or answer key."""
import json
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "processed"
IGNORE = set("the and for how can who when where what which should does must why under that any are with from they about before after into act shall their this have there may obtain concerning".split())


def words(text):
    def stem(w):
        if w.endswith("ment") and len(w) > 9:
            return w[:-4].rstrip("e")
        if w.endswith("ies"):
            return w[:-3] + "y"
        if w.endswith("ing") and len(w) > 6:
            w = w[:-3]
        elif w.endswith("ed") and len(w) > 4:
            w = w[:-2]
        elif w.endswith("s") and len(w) > 4:
            w = w[:-1]
        return w.rstrip("e")
    return {stem(w) for w in re.findall("[a-z]{3,}", text.lower()) if w not in IGNORE}


def editorial_tails(pages):
    """Find parts of numbered amendment footers left by line-based cleaning."""
    from chunk import clean_text, join_split_headings
    tails = {}
    for page in pages:
        text = page["text"].rstrip()
        # Only recognise a separate block of editorial notes at the watermark.
        if not text.endswith("\nIndiaCode"):
            continue
        start = re.search(
            r"\n[ \t]*\n[ \t]*1\.[ \t]+(?:(?:Subs?\.|Ins\.) +by\b|"
            r"(?:The word|Clauses?) [^\n]{1,70}omitted by\b)", text)
        if start:
            tail = join_split_headings(clean_text(text[start.start():]))
            remaining = " ".join(line.strip() for line in tail.splitlines() if line.strip())
            if remaining:
                tails[page["act"], page["page"]] = remaining
    return tails


def reader_text(section, tails):
    """Keep index offsets stable while hiding only exact page-end notes."""
    text = section["text"]
    for part in section["page_map"]:
        tail = tails.get((section["act"], part["page"]))
        a, b = part["start"], part["end"]
        if tail and text[a:b].endswith(" " + tail):
            text = text[:b - len(tail)] + " " * len(tail) + text[b:]
    return text


@lru_cache(maxsize=1)
def library():
    groups = defaultdict(list)
    by_id = {}
    for line in (DATA / "section_chunks.jsonl").read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        groups[(row["act"], row["sections"][0])].append(row)
        by_id[row["chunk_id"]] = row
    sections = []
    for line in (DATA / "sections.jsonl").read_text(encoding="utf8").splitlines():
        s = json.loads(line)
        group = groups[s["act"], s["section"]]
        for row in group:
            if s["text"][row["start_char"]:row["end_char"]] != row["text"]:
                raise ValueError("Index and section text disagree")
        sections.append(s)
    from build_chunks import build_page_map, locate_sections
    pages = [json.loads(x) for x in (DATA / "pages.jsonl").read_text(encoding="utf8").splitlines()]
    locate_sections(sections, build_page_map(pages))
    tails = editorial_tails(pages)
    prepared = []
    for s in sections:
        # The original chunks remain unchanged for index integrity checks.
        body = reader_text(s, tails)
        s["has_footer"] = body != s["text"]
        s["text"] = body
        group = groups[s["act"], s["section"]]
        prepared.append((s, group, words(s["title"]), words(s["text"])))
    return by_id, prepared



# Restrict a named Act before comparing section numbers across statutes.
ACT_NAMES = (
    (r"\b(?:rti|right to information)\b", "Right to Information"),
    (r"\b(?:consumer protection|cpa)\b", "Consumer Protection"),
    (r"\b(?:information technology|it act)\b", "Information Technology"),
)


def scope(question):
    names = [name for pattern, name in ACT_NAMES if re.search(pattern, question, re.I)]
    numbers = re.findall(r"\b(?:section|sec\.?)\s*(\d+[a-z]*)\b", question, re.I)
    return names, {x.upper() for x in numbers}


def topic_score(question, s):
    """Reward the actual subject and action, especially in the heading."""
    query = words(question)
    title = words(s["title"])
    common = query & title
    if not common:
        return 0
    return .18 * len(common) / max(len(title), len(query))


def candidate_sections(question, ranked, scores, definition):
    """Keep independent routes to relevant law, even when a heading outranks a vector."""
    names, numbers = scope(question)
    pool = [(value, s, group) for value, s, group in ranked
            if (not names or any(s["act"].startswith(n) for n in names))
            and (not numbers or s["section"].upper() in numbers)]
    if not pool:
        return []
    if numbers and not names and len({s["act"] for _, s, _ in pool}) > 1:
        return []  # The same number occurs in several Acts.
    first = pool[0]
    if numbers or (definition and "definition" in first[1]["title"].lower()):
        return [first]
    if first[1]["section"] == "10A" and first[1]["act"].startswith("Information Technology"):
        return [first]  # Keep the existing single-clause guard.

    def similarity(item):
        s = item[1]
        return scores.get((s["act"], s["section"]), 0)

    query = words(question)
    def lexical(item):
        s = item[1]
        # A term in a title is useful even when the passage is outside the top five.
        title = words(s["title"])
        shared = query & title
        if not shared or "definition" in title:
            return 0
        coverage = len(shared) / max(1, len(query))
        precision = len(shared) / max(1, len(title))
        return coverage + precision

    result = [first]
    vector = max(pool, key=similarity)
    if vector != first and similarity(vector) >= .35:
        result.append(vector)
    heading = max(pool, key=lexical)
    if heading not in result and lexical(heading) >= .95:
        result.append(heading)
    for item in pool[1:]:
        if len(result) >= 3 or item[0] < first[0] - .25:
            break
        if item not in result and (similarity(item) or lexical(item) >= .65):
            result.append(item)
    return result


def context(question, matches):
    """Use the vector threshold first, then rank sections and restore nearby clauses."""
    if not matches or not matches[0].get("chunk_id","").startswith("section_"):
        return matches
    by_id,sections = library()
    scores = {}
    for m in matches:
        saved = by_id[m["chunk_id"]]
        if saved["text"] != m["text"] or saved["act"] != m["act"] or saved["sections"] != m["sections"]:
            raise ValueError("Rebuild the search index for these documents")
        key = m["act"], m["sections"][0]
        scores[key] = max(scores.get(key,0),m["score"])
    query = words(question)
    is_definition = re.search(r"\b(define|qualif\w* as|meaning of|counts? as|meant by|who is|what is a[n]?)\b",question,re.I)
    ranked = []
    for s,group,title,body in sections:
        key = s["act"],s["section"]
        semantic = scores.get(key,0)
        title_hits = query & title
        hit = len(query & body) / max(1,len(query))
        score = semantic + .24*hit + .08*len(title_hits) + topic_score(question, s)
        if title_hits and title <= query:
            score += .18
        if len(title_hits) >= 2:
            score += .12 * len(title_hits) / len(title)
        # Match "who can <verb>" to statutory lists introduced by "may be <verb> by".
        actor = re.search(r"\bwho (?:can|may|must|shall) (\w+)",question,re.I)
        if actor and hit >= .6:
            verb = actor[1].lower().rstrip("e")
            if re.search(r"\b(?:may|can|must|shall) be "+verb+r"\w{0,3}\b[^.;]{0,85}\bby\b",s["text"],re.I):
                score += .85
        if "remedy" in query and re.search(r"\b(?:refund|replace|compensation|damages)\b",s["text"],re.I):
            score += .25
        if "rti" in query and "Right to Information" in s["act"]:
            score += .15
        # A verb, its object and a nearby actor can identify a procedure missed by embeddings.
        if len(query) >= 3 and hit >= .75:
            proximity = max(len(query & words(row["text"][:480])) for row in group)
            if proximity >= 3:
                score += .12 * proximity
        if "definition" in title:
            score -= .20
            if is_definition:
                for match in re.finditer(r'“([^”]{2,80})”\s+(?:means|includes)\b',s["text"]):
                    if words(match[1]) and words(match[1]) <= query and match[1].lower() in question.lower():
                        score += 2
                        break
        ranked.append((score,s,group))
    ranked.sort(key=lambda x:x[0],reverse=True)
    candidates = candidate_sections(question, ranked, scores, is_definition)
    selected = []
    for position, (score, s, group) in enumerate(candidates):
        remaining = 5 - len(selected)
        if not remaining:
            break
        start,stop=0,len(s["text"])
        if "definition" in s["title"].lower() and is_definition:
            terms = [m for m in re.finditer(r'“([^”]{2,80})”\s+(?:means|includes)\b',s["text"])
                     if m[1].lower() in question.lower()]
            if terms:
                m=max(terms,key=lambda x: len(x[1]))
                start=m.start()
                end=re.search(r'\(\w+\)\s+“[^”]+”\s+(?:means|includes)',s["text"][m.end():])
                stop=m.end()+end.start() if end else stop
        if stop-start>4800:
            pivot=max(group,key=lambda p:len(query & words(p["text"]))+
                      int(any(m["chunk_id"]==p["chunk_id"] for m in matches)))
            start=max(start,min(stop-4800,pivot["start_char"]-1700))
            stop=min(stop,start+4800)
        # Preserve all the primary rule's clauses. Reserve space for a competing
        # section instead of spending every available tag on one long list.
        spans_here = list(spans(s["text"], start, stop))
        if position == 0:
            slots = 4
            if len(spans_here) > slots:
                spans_here = spans_here[:slots-1] + [(spans_here[slots-1][0], stop)]
        else:
            room = 6800 - sum(len(m["text"]) for m in selected)
            if room < 180:
                break
            if stop-start <= min(2800, room):
                spans_here = [(start, stop)]
            else:
                def relevance(bounds):
                    a, b = bounds
                    return len(query & words(s["text"][a:b]))
                choices = [item for item in spans_here if item[1]-item[0] <= room]
                if not choices:
                    continue
                spans_here = [max(choices, key=relevance)]
        for a,b in spans_here:
            text = s["text"][a:b]
            if s["has_footer"]:
                a += len(text) - len(text.lstrip())
                b -= len(text) - len(text.rstrip())
                if a >= b:
                    continue
                text = " ".join(text.split())
            pages=[pg["page"] for pg in s["page_map"] if pg["start"]<b and a<pg["end"]]
            ids=[p["chunk_id"] for p in group if p["start_char"]<b and a<p["end_char"]]
            selected.append(dict(chunk_id=f"{ids[0]}:{a}-{b}",index_ids=ids,
                sections=[s["section"]],act=s["act"],titles=[s["title"]],pages=pages,
                start_page=pages[0],end_page=pages[-1],text=text,
                rank=len(selected)+1,score=scores.get((s["act"],s["section"]))))
    return selected


def spans(text,start,stop):
    """Use section-relative offsets so each excerpt can be reproduced exactly."""
    while stop-start>1500:
        block=text[start:stop]
        cuts=[m.start() for m in re.finditer(r" (?=\(\d+\) [A-Z])",block)
              if 640<=m.start()<=1450]
        if not cuts:
            cuts=[m.start() for m in re.finditer(r"(?<=[.;]) ",block) if 650<=m.start()<=1450]
        cut=start+(max(cuts) if cuts else block.rfind(" ",900,1400))
        if cut<=start:
            cut=start+1300
        yield start,cut
        start=cut
        while start<stop and text[start].isspace():
            start+=1
    if start<stop:
        yield start,stop
