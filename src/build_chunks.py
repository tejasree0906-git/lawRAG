import json
from pathlib import Path

from chunk import (
    clean_text,
    join_split_headings,
    validate_sections
)


# -----------------------------------------
# 1. Configuration
# -----------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"

SECTION_SIZE = 1000
FIXED_SIZE = 500
OVERLAP = 100


# -----------------------------------------
# 2. Load JSONL files
# -----------------------------------------

def load_jsonl(filename):

    filepath = DATA_DIR / filename

    with filepath.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


# -----------------------------------------
# 3. Save and verify JSONL files
# -----------------------------------------

def save_jsonl(records, filename):

    filepath = DATA_DIR / filename

    with filepath.open("w", encoding="utf-8") as file:

        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    if load_jsonl(filename) != records:
        raise ValueError(f"Save verification failed: {filename}")

    print(f"Saved and verified {len(records)} records: {filename}")


# -----------------------------------------
# 4. Generate overlapping text windows
# -----------------------------------------

def create_windows(text, size, overlap):

    if not 0 <= overlap < size:
        raise ValueError("Invalid chunk size or overlap")

    start = 0

    while start < len(text):

        end = min(start + size, len(text))

        yield start, end, text[start:end]

        if end == len(text):
            break

        start = end - overlap


# -----------------------------------------
# 5. Recover original PDF page locations
# -----------------------------------------

def build_page_map(pages):

    documents = {}

    for page in pages:

        act = page["act"]

        text = clean_text(page["text"])
        text = join_split_headings(text)

        text = " ".join(
            line.strip()
            for line in text.splitlines()
            if line.strip()
        )

        if not text:
            continue

        if act not in documents:
            documents[act] = {
                "text": "",
                "pages": []
            }

        document = documents[act]

        if document["text"]:
            document["text"] += " "

        start = len(document["text"])

        document["text"] += text

        end = len(document["text"])

        document["pages"].append({
            "page": page["page"],
            "start": start,
            "end": end
        })

    return documents


# -----------------------------------------
# 6. Locate sections inside source pages
# -----------------------------------------

def locate_sections(sections, documents):

    for section in sections:

        act = section["act"]
        document = documents[act]

        start = document["text"].find(section["text"])

        if start == -1:
            raise ValueError(
                f"Source text missing: {act} "
                f"Section {section['section']}"
            )

        end = start + len(section["text"])

        locations = []

        for page in document["pages"]:

            if page["start"] < end and page["end"] > start:

                locations.append({
                    "page": page["page"],
                    "start": max(page["start"], start) - start,
                    "end": min(page["end"], end) - start
                })

        if (
            not locations
            or locations[0]["page"] != section["start_page"]
            or locations[-1]["page"] != section["end_page"]
        ):
            raise ValueError(
                f"Page mapping mismatch: {act} "
                f"Section {section['section']}"
            )

        section["page_map"] = locations


# -----------------------------------------
# 7. Find source pages for a chunk
# -----------------------------------------

def get_pages(page_map, start, end):

    return [
        item["page"]
        for item in page_map
        if item["start"] < end and item["end"] > start
    ]


# -----------------------------------------
# 8. Section-based chunking
# -----------------------------------------

def create_section_chunks(sections):

    chunks = []

    for section in sections:

        for start, end, text in create_windows(
            section["text"],
            SECTION_SIZE,
            OVERLAP
        ):

            pages = get_pages(
                section["page_map"],
                start,
                end
            )

            chunks.append({
                "chunk_id": f"section_{len(chunks) + 1:04d}",
                "method": "section",
                "act": section["act"],
                "sections": [section["section"]],
                "titles": [section["title"]],
                "section_start_pages": [section["start_page"]],
                "start_page": pages[0],
                "end_page": pages[-1],
                "pages": pages,
                "start_char": start,
                "end_char": end,
                "text": text
            })

    return chunks


# -----------------------------------------
# 9. Fixed-size chunking
# -----------------------------------------

def create_fixed_chunks(sections):

    chunks = []

    acts = list(dict.fromkeys(
        section["act"] for section in sections
    ))

    for act in acts:

        full_text = ""
        boundaries = []

        for section in sections:

            if section["act"] != act:
                continue

            if full_text:
                full_text += "\n"

            start = len(full_text)

            full_text += section["text"]

            end = len(full_text)

            boundaries.append({
                "start": start,
                "end": end,
                "section": section
            })

        for start, end, text in create_windows(
            full_text,
            FIXED_SIZE,
            OVERLAP
        ):

            numbers = []
            titles = []
            section_start_pages = []
            pages = set()

            for boundary in boundaries:

                if boundary["start"] >= end:
                    continue

                if boundary["end"] <= start:
                    continue

                section = boundary["section"]

                numbers.append(section["section"])
                titles.append(section["title"])
                section_start_pages.append(section["start_page"])

                local_start = max(
                    0,
                    start - boundary["start"]
                )

                local_end = min(
                    len(section["text"]),
                    end - boundary["start"]
                )

                pages.update(
                    get_pages(
                        section["page_map"],
                        local_start,
                        local_end
                    )
                )

            pages = sorted(pages)

            chunks.append({
                "chunk_id": f"fixed_{len(chunks) + 1:04d}",
                "method": "fixed",
                "act": act,
                "sections": numbers,
                "titles": titles,
                "section_start_pages": section_start_pages,
                "start_page": pages[0],
                "end_page": pages[-1],
                "pages": pages,
                "start_char": start,
                "end_char": end,
                "text": text
            })

    return chunks


# -----------------------------------------
# 10. Validate generated chunks
# -----------------------------------------

def validate_chunks(chunks, size, method):

    if not chunks:
        raise ValueError("No chunks generated")

    seen = set()
    previous = None

    for chunk in chunks:

        chunk_id = chunk["chunk_id"]

        if chunk_id in seen:
            raise ValueError(f"Duplicate ID: {chunk_id}")

        seen.add(chunk_id)

        if not chunk["text"].strip():
            raise ValueError(f"Empty chunk: {chunk_id}")

        if len(chunk["text"]) > size:
            raise ValueError(f"Oversized chunk: {chunk_id}")

        if not chunk["sections"] or not chunk["pages"]:
            raise ValueError(f"Missing metadata: {chunk_id}")

        if chunk["start_page"] > chunk["end_page"]:
            raise ValueError(f"Invalid pages: {chunk_id}")

        if method == "section" and len(chunk["sections"]) != 1:
            raise ValueError(f"Multiple sections: {chunk_id}")

        if previous:

            same_source = previous["act"] == chunk["act"]

            if method == "section":
                same_source = (
                    same_source
                    and previous["sections"] == chunk["sections"]
                )

            if same_source:

                if (
                    previous["end_char"] - chunk["start_char"]
                    != OVERLAP
                ):
                    raise ValueError(
                        f"Incorrect overlap: {chunk_id}"
                    )

                if (
                    previous["text"][-OVERLAP:]
                    != chunk["text"][:OVERLAP]
                ):
                    raise ValueError(
                        f"Overlap text mismatch: {chunk_id}"
                    )

        previous = chunk

    print(f"{method} chunk validation passed!")


# -----------------------------------------
# 11. Main pipeline
# -----------------------------------------

def main():

    pages = load_jsonl("pages.jsonl")
    sections = load_jsonl("sections.jsonl")

    print(f"Loaded {len(pages)} pages")
    print(f"Loaded {len(sections)} sections")

    validate_sections(sections)

    documents = build_page_map(pages)

    locate_sections(sections, documents)

    print("\nSource page mapping verified!")

    section_chunks = create_section_chunks(sections)
    fixed_chunks = create_fixed_chunks(sections)

    print("\n--- CHUNKING RESULTS ---")

    print("Section-based chunks:", len(section_chunks))
    print("Fixed-size chunks:", len(fixed_chunks))

    validate_chunks(
        section_chunks,
        SECTION_SIZE,
        "section"
    )

    validate_chunks(
        fixed_chunks,
        FIXED_SIZE,
        "fixed"
    )

    save_jsonl(
        section_chunks,
        "section_chunks.jsonl"
    )

    save_jsonl(
        fixed_chunks,
        "fixed_chunks.jsonl"
    )

    print("\n--- SAMPLE CHUNK ---")

    print(
        json.dumps(
            section_chunks[0],
            indent=4,
            ensure_ascii=False
        )
    )

    print("\nChunking completed successfully!")


if __name__ == "__main__":
    main()