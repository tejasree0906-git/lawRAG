"""Check final claims against the passages displayed by the reader."""
import re
from collections import defaultdict
from decimal import Decimal

from grounding import words

_SMALL = ("zero one two three four five six seven eight nine ten eleven twelve "
          "thirteen fourteen fifteen sixteen seventeen eighteen nineteen").split()
_VALUES = {name: value for value, name in enumerate(_SMALL)}
_VALUES.update({name: value * 10 for value, name in enumerate(
    "twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)})
_SCALE = {"hundred": 100, "thousand": 1000, "lakh": 100000, "crore": 10000000}
_NUM = r"(?:\d+(?:\.\d+)?|" + "|".join([*_VALUES, *_SCALE]) + r")"
_QUANTITY = re.compile(
    rf"(?<!\w)(?P<currency>₹|rs\.?|inr)?\s*(?P<number>{_NUM}(?:\s+(?:and\s+)?{_NUM})*)"
    r"\s*(?P<unit>rupees?|hours?|days?|months?|years?|weeks?|percent|%|minutes?)?(?!\w)"
)
_UNITS = {"rupee": "money", "percent": "%"}
_STOP = words("act law information rule authority person people may can must shall "
              "provided provisions applicable allowed required according anyone "
              "including also give given within date made concerned considered")


_GENERIC = words("other through order commission may award rules court person party "
                 "also information rights action public relevant details any such law "
                 "subject must make provide under shall time certain include")


def quantities(text):
    """Compare full values and units. Five lakh is distinct from twenty-five lakh."""
    text = re.sub(r"[-‐‑–]", " ", text.lower()).replace("per cent", "percent")
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    result = set()
    for match in _QUANTITY.finditer(text):
        parts = match["number"].split()
        unit = (match["unit"] or "").rstrip("s")
        if not unit and (match["currency"] or parts[-1] in ("lakh", "crore")):
            unit = "money"
        if not unit:
            continue
        total = current = Decimal(0)
        for part in parts:
            if part == "and":
                continue
            if part in _SCALE:
                current = (current or 1) * _SCALE[part]
                if _SCALE[part] >= 1000:
                    total += current
                    current = Decimal(0)
            else:
                current += _VALUES[part] if part in _VALUES else Decimal(part)
        result.add((total + current, _UNITS.get(unit, unit)))
    return result


def _terms(text):
    return words(text) - _STOP


def _key(row):
    return row["act"], tuple(row["sections"])


def verify_points(points, sources, question=""):
    """Verify even edited claims. A continuation must be in the same provision."""
    groups = defaultdict(list)
    for point in points:
        groups[point["claim"]].append(point)
    # Two individually valid points can merge into one claim in the reader.
    # Never let that pool evidence (especially amounts) from different rules.
    for refs in groups.values():
        if any(p["tag"] not in sources for p in refs):
            return [], "unknown_source"
        if len({_key(p) for p in refs}) != 1:
            return [], "mixed_provisions"
    checked = []
    terms = {tag: _terms(row["text"]) for tag, row in sources.items()}
    # A more specific competing provision may cover the exact subject
    # whereas the cited one only shares generic words with the question.
    query = _terms(question)
    by_section = defaultdict(set)
    for tag, row in sources.items():
        by_section[_key(row)].update(terms[tag])
    cited = set().union(*(by_section[_key(p)] for p in points))
    best = max((len(query & body) for body in by_section.values()), default=0)
    if len(query & cited) + 2 <= best and len(query & cited) < best * .6:
        return [], "topic_mismatch"
    for claim, refs in groups.items():
        used = {p["tag"] for p in refs}
        for p in refs:
            row = sources[p["tag"]]
            if (p["chunk_id"] != row["chunk_id"] or _key(p) != _key(row)
                    or p["page"] != row["start_page"] or not p["quote"]
                    or p["quote"] not in " ".join(row["text"].split())):
                return [], "invalid_source"
        tokens = _terms(claim)
        # If a point uses distinctive language from another part of this section,
        # attach that part too. Never borrow an amount from a neighbouring section.
        keys = {_key(p) for p in refs}
        paired = {k: v for k, v in sources.items() if _key(v) in keys}
        covered = _terms(" ".join(p["quote"] for p in refs))
        remaining = set(paired) - used
        while remaining:
            best = max(sorted(remaining), key=lambda tag: len((tokens - covered - _GENERIC) & terms[tag]))
            gain = (tokens - covered - _GENERIC) & terms[best]
            if len(gain) < 2 and not any(len(w) >= 7 for w in gain):
                break
            row = paired[best]
            refs.append(dict(refs[0], tag=best, chunk_id=row["chunk_id"], act=row["act"],
                             sections=row["sections"], page=row["start_page"],
                             quote=" ".join(row["text"].split()), origin="continuation"))
            remaining.remove(best)
            covered |= terms[best]
        for tag in sources.keys() - paired.keys():
            distinctive = (tokens - covered) & terms[tag]
            if len(distinctive) >= 2 and len(distinctive) >= len(tokens & covered):
                return [], "wrong_provision"
        evidence = " ".join(p["quote"] for p in refs)
        if quantities(claim) - quantities(evidence):
            return [], "unsupported_quantity"
        if not refs[0]["limited_ground"] and tokens:
            if len(tokens & covered) < min(2 if len(tokens) >= 5 else 1, len(tokens)):
                return [], "insufficient_evidence"
        checked.extend(refs)
    return checked, "citation_checked"


# Direct attention to small clauses that can change the main rule. These are
# reading prompts only. The retrieved text remains the sole source of facts.
_CHECKS = (
    (r"notwithstanding anything inconsistent", "Limit priority to conflicting provisions. Preserve any carve-outs."),
    (r"subject to|without prejudice|notwithstanding", "How other rules still apply"),
    (r"provided(?: also| further)? that|except|unless|other than|does not apply",
     "Who or what is excluded and every exception"),
    (r"within|after the expiry|sufficient cause", "Deadline, starting event and late requests"),
    (r"explanation|means|includes", "Definitions and special cases"),
    (r"knowingly|knowing|dishonestly|fraudulently|intentionally|reason to believe",
     "What the person did and what they had to know or intend"),
    (r"grounds? of|grounds? for|reasons? for", "Permitted reasons"),
    (r"opportunity|heard|notice", "Notice and the chance to respond"),
)


def clause_checks(text):
    return [label for pattern, label in _CHECKS
            if re.search(r"\b(?:" + pattern + r")\b", text, re.I)]


def _missing_details(text, answer):
    """Find short, self-contained qualifiers. Never cut off a longer clause."""
    # Keep the original spelling and punctuation. Don't turn an extract into
    # an independent legal conclusion or interpret an unresolved cross-reference.
    def extracts(pattern):
        for match in re.finditer(pattern, text, re.I):
            yield match[0].strip()

    for excerpt in extracts(r"\bwithin [^,;:.]{1,90}(?=[,;:.])"):
        times = {q for q in quantities(excerpt) if q[1] in {"day", "hour", "week", "month", "year"}}
        if times - quantities(answer):
            yield "Check the time limit", excerpt
    for excerpt in extracts(r"\b(?:except|other than|unless)\b[^,;:.]{2,90}(?=[;:.])"):
        key = _terms(excerpt) - words("unless except other than")
        if key and not key & _terms(answer):
            yield "Check the exception", excerpt
    for excerpt in extracts(r"\bprovided(?: also| further)? that no\b[^.;:]{4,185}[.]"):
        key = _terms(excerpt) - _GENERIC - words("provided further also not unless")
        if "unless" in excerpt.lower():
            condition = re.split(r"\bunless\b", excerpt, flags=re.I)[-1]
            if len((_terms(condition) - _GENERIC) & _terms(answer)) >= 3:
                continue
        if len(key - _terms(answer)) >= 3 and len(key & _terms(answer)) < len(key) / 2:
            yield "Check this restriction", excerpt
    for excerpt in extracts(r"\b(?:knowingly|knowing|dishonestly|fraudulently|intentionally)\b[^,;:.]{1,115}(?=[,;:.])"):
        if not re.search(r"\b(?:know\w*|knew|believ\w*|dishonest\w*|fraud\w*|intent\w*)\b", answer, re.I):
            yield "Check what the person had to know or intend", excerpt
    for excerpt in extracts(r"\bExplanation[.]\s*[–—-]\s*[^.;:]{5,155}\bmeans [^.;:]{2,65}[.]"):
        meaning = re.split(r"\bmeans ", excerpt, flags=re.I)[-1]
        if _terms(meaning) and not _terms(meaning) & _terms(answer):
            yield "Check the definition", excerpt


def preserve_limits(points, sources):
    """Flag potential omissions alongside the answer, using exact cited words."""
    if not points or any(p["limited_ground"] for p in points):
        return points
    result = list(points)
    for tag in dict.fromkeys(p["tag"] for p in points):
        row = sources[tag]
        same = [p for p in points if _key(p) == _key(row)]
        text = " ".join(row["text"].split())
        # A fragment of a long list could impose an unrelated condition.
        if (sum(_key(s) == _key(row) for s in sources.values()) != 1
                or len(text) > 1500 or re.search(r":(?!0-)\d+-\d+$", row["chunk_id"])):
            continue
        if not text.endswith((".", "]")):
            continue
        answer = " ".join(p["claim"] for p in same)
        ref = next(p for p in same if p["tag"] == tag)
        seen = set()
        for label, excerpt in _missing_details(text, answer):
            if any(excerpt in x for x in seen) or excerpt not in ref["quote"]:
                continue
            seen.add(excerpt)
            note = f"{label}. The source says “{excerpt}”"
            result.append(dict(ref, claim=note, origin="source_warning"))
    return result
