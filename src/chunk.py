import json
from pathlib import Path
import re
ROOT = Path(__file__).resolve().parents[1]
OUTPUT_FILE = ROOT / "data" / "processed" / "sections.jsonl"
INPUT_FILE = ROOT / "data" / "processed" / "pages.jsonl"


def load_pages():

    with INPUT_FILE.open(encoding="utf-8") as file:
        pages = [json.loads(line) for line in file]

    return pages

def clean_text(text):

    text = re.sub(
        r"(?m)^[ \t]*\d+\.[ \t]+The words [^\n]*omitted by[^\n]*"
        r"(?:\n[ \t]*\(w\.e\.f\. [\d-]+\)\.)?",
        "",
        text
    )
    lines = text.splitlines()

    cleaned_lines = []

    for line in lines:

        if line.strip().startswith(
            "*. Vide Notifn. No. S.O. 3912(E)"
        ):
            break   

        if line.strip() == "IndiaCode":
            continue

        if re.match(r"^\d+\.\s+(Subs\.|Ins\.)\s+by\b", line.strip()):
            continue

        cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()

def join_split_headings(text):

    lines = text.splitlines()
    merged_lines = []

    i = 0

    while i < len(lines):

        line = lines[i].strip()

        if i + 1 < len(lines):

            next_line = lines[i + 1].strip()

            if (
                re.match(r"^(?:\d+\[)?\d+[A-Z]*\.\s+[A-Z]", line)
                and not re.search(r"\.[–—]", line)
                and not line.endswith(".")
                and re.match(r"^[A-Za-z].*?\.[–—]", next_line)
            ):

                line = line + " " + next_line
                i += 1

        merged_lines.append(line)
        i += 1

    return "\n".join(merged_lines)

def detect_heading(line):

    pattern = r"^(?:\d+\[)?(\d+[A-Z]*)\.\s+(.+?)\.[–—]"

    match = re.match(pattern, line.strip())

    if match:

        section = match.group(1)
        title = match.group(2)

        date_pattern = r"\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]+,\s+\d{4}"

        if re.fullmatch(date_pattern, title):
            return None

        return section, title

    return None

def extract_section(pages, act_name, target_section):

    collecting = False
    section_lines = []

    start_page = None
    end_page = None
    title = None

    for page in pages:

        if page["act"] != act_name:
            continue

        for line in page["text"].splitlines():

            line = line.strip()

            if not line:
                continue

            heading = detect_heading(line)

            if collecting and (
                heading
                or line.startswith("CHAPTER ")
                or re.match(
                    r"^(?:\d+\[)?THE FIRST SCHEDULE\b",
                    line
                )
                or line.startswith(
                    "STATEMENT OF OBJECTS AND REASONS"
                )
                or re.match(
                    r"^\d+[A-Z]*\.\s+\[",
                    line
                )
            ):
                collecting = False
                break

            if heading and heading[0] == target_section:

                collecting = True
                start_page = page["page"]
                title = heading[1]

            if collecting:
                section_lines.append(line)
                end_page = page["page"]

        if start_page is not None and not collecting:
            break

    if start_page is None:
        return None

    return {
        "act": act_name,
        "section": target_section,
        "title": title,
        "start_page": start_page,
        "end_page": end_page,
        "text": " ".join(section_lines)
    }

def find_all_headings(pages):

    headings = []

    for page in pages:

        for line in page["text"].splitlines():

            result = detect_heading(line)

            if result:

                section, title = result

                headings.append({
                    "act": page["act"],
                    "section": section,
                    "title": title,
                    "page": page["page"]
                })

    return headings

def extract_all_sections(pages, headings):

    sections = []

    for heading in headings:

        section = extract_section(
            pages,
            heading["act"],
            heading["section"]
        )

        if section:
            sections.append(section)

    return sections

def validate_sections(sections):

    expected_counts = {
        "Right to Information Act, 2005": 31,
        "Consumer Protection Act, 2019": 107,
        "Information Technology Act, 2000": 109
    }

    page_limits = {
        "Right to Information Act, 2005": 25,
        "Consumer Protection Act, 2019": 42,
        "Information Technology Act, 2000": 44
    }

    seen = set()
    counts = {}

    for section in sections:

        act = section["act"]
        number = section["section"]

        key = (act, number)

        if act not in expected_counts:
            raise ValueError(f"Unknown Act: {act}")

        if not number.strip():
            raise ValueError("Missing section number")

        if key in seen:
            raise ValueError(f"Duplicate section: {key}")

        seen.add(key)

        if not section["title"].strip():
            raise ValueError(f"Empty title: {key}")

        if not section["text"].strip():
            raise ValueError(f"Empty text: {key}")

        start = section["start_page"]
        end = section["end_page"]

        if type(start) is not int or type(end) is not int:
            raise ValueError(f"Invalid page type: {key}")

        if not 1 <= start <= end <= page_limits[act]:
            raise ValueError(f"Invalid pages: {key}")

        if "IndiaCode" in section["text"]:
            raise ValueError(f"Watermark found: {key}")

        counts[act] = counts.get(act, 0) + 1

    if counts != expected_counts:
        raise ValueError(f"Section count mismatch: {counts}")

    print("\nSection validation passed!")
    print(f"Validated {len(sections)} sections.")

def save_sections(sections):

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:

        for section in sections:

            file.write(
                json.dumps(section, ensure_ascii=False) + "\n"
            )

    print(f"\nSaved {len(sections)} sections.")

    with OUTPUT_FILE.open(encoding="utf-8") as file:

        saved_sections = [
            json.loads(line) for line in file
        ]

    if saved_sections != sections:
        raise ValueError("Saved sections do not match!")

    print("Save and reload verification passed!")


def main():

    pages = load_pages()

    print(f"Loaded {len(pages)} pages")

    for page in pages:

        page["text"] = clean_text(page["text"])
        page["text"] = join_split_headings(page["text"])

    headings = find_all_headings(pages)

    print(f"Detected {len(headings)} headings")

    sections = extract_all_sections(pages, headings)

    print(f"Extracted {len(sections)} sections")

    validate_sections(sections)

    save_sections(sections)


if __name__ == "__main__":
    main()

