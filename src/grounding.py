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
        sections.append((s,group,words(s["title"]),words(s["text"])))
    from build_chunks import build_page_map, locate_sections
    pages = [json.loads(x) for x in (DATA / "pages.jsonl").read_text(encoding="utf8").splitlines()]
    locate_sections([item[0] for item in sections], build_page_map(pages))
    return by_id,sections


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
        score = semantic + .24*hit + .08*len(title_hits)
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
    selected = []
    for score,s,group in ranked[:2]:
        if len(selected)>=5 or score < ranked[0][0]-.12 or len(selected)>=2:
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
        # Keep complete clauses in their original order, without overlapping fragments.
        for a,b in spans(s["text"],start,stop):
            if len(selected)==5:
                break
            pages=[pg["page"] for pg in s["page_map"] if pg["start"]<b and a<pg["end"]]
            ids=[p["chunk_id"] for p in group if p["start_char"]<b and a<p["end_char"]]
            selected.append(dict(chunk_id=f"{ids[0]}:{a}-{b}",index_ids=ids,
                sections=[s["section"]],act=s["act"],titles=[s["title"]],pages=pages,
                start_page=pages[0],end_page=pages[-1],text=s["text"][a:b],
                rank=len(selected)+1,score=scores.get((s["act"],s["section"]))))
    return selected or matches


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
