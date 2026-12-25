import json
import sys
from pathlib import Path

import pymupdf

from extract import PDFS, RAW_DIR


# -----------------------------------------
# 1. Configuration
# -----------------------------------------

ROOT = Path(__file__).resolve().parents[1]

EVAL_DIR = ROOT / "data" / "evaluation"

SECTIONS_FILE = (
    ROOT / "data" / "processed" / "sections.jsonl"
)

PDF_LOOKUP = {
    act: RAW_DIR / filename
    for filename, act in PDFS.items()
}


# -----------------------------------------
# 2. Load JSONL records
# -----------------------------------------

def load_jsonl(filepath):

    with filepath.open(encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


# -----------------------------------------
# 3. Save progress safely
# -----------------------------------------

def save_progress(records, filepath):

    temporary_file = filepath.with_suffix(".tmp")

    with temporary_file.open(
        "w",
        encoding="utf-8"
    ) as file:

        for record in records:

            file.write(
                json.dumps(record, ensure_ascii=False)
                + "\n"
            )

    saved = load_jsonl(temporary_file)

    if saved != records:
        raise ValueError("Save verification failed")

    temporary_file.replace(filepath)


# -----------------------------------------
# 4. Show the original PDF page text
# -----------------------------------------

def show_pdf_page(act, page_number):

    pdf_path = PDF_LOOKUP[act]

    with pymupdf.open(pdf_path) as document:

        if not 1 <= page_number <= document.page_count:
            raise ValueError("Invalid PDF page")

        page = document[page_number - 1]

        print("\n" + "-" * 70)
        print("ORIGINAL PDF TEXT")
        print("Act:", act)
        print("PDF page:", page_number)
        print("-" * 70)

        print(page.get_text())


# -----------------------------------------
# 5. Show candidate evidence
# -----------------------------------------

def show_candidate(record, lookup):

    act = record["expected_act"]

    for number in record["expected_sections"]:

        section = lookup[(act, number)]

        print("\nAct:", act)
        print("Section:", number)
        print("Title:", section["title"])

        print(
            "Candidate pages:",
            record["candidate_pages"]
        )

        print("\nExtracted passage:\n")

        print(section["text"])


# -----------------------------------------
# 6. Review an answerable question
# -----------------------------------------

def review_supported(record):

    candidate_pages = record["candidate_pages"]

    while True:

        raw_pages = input(
            "\nSupporting PDF pages, separated by commas: "
        ).strip()

        try:

            pages = sorted({
                int(value.strip())
                for value in raw_pages.split(",")
            })

        except ValueError:

            print("Enter valid page numbers.")
            continue

        if not pages or not set(pages).issubset(
            set(candidate_pages)
        ):

            print(
                "Use the candidate pages or flag the record."
            )

            continue

        break

    print("\nEnter the essential answer points.")
    print("Separate multiple points using |")

    while True:

        raw_points = input("\nExpected points: ").strip()

        points = [
            point.strip()
            for point in raw_points.split("|")
            if point.strip()
        ]

        if points:
            break

        print("At least one expected point is required.")

    notes = input(
        "Review notes (optional): "
    ).strip()

    print("\nReview summary")
    print("Pages:", pages)
    print("Points:", points)

    confirm = input(
        "Confirm evidence and approve? (y/n): "
    ).strip().lower()

    if confirm != "y":
        return False

    record["expected_pages"] = pages
    record["expected_points"] = points
    record["review_notes"] = notes
    record["reviewed"] = True

    return True


# -----------------------------------------
# 7. Review an unsupported question
# -----------------------------------------

def review_unsupported(record):

    print("\nCandidate label: UNSUPPORTED")

    print(
        "Check whether the three Acts provide "
        "sufficient evidence."
    )

    reason = input(
        "\nWhy is this question unsupported? "
    ).strip()

    if not reason:

        print("A reason is required.")
        return False

    confirm = input(
        "Confirm unsupported label? (y/n): "
    ).strip().lower()

    if confirm != "y":
        return False

    record["expected_pages"] = []
    record["expected_points"] = []
    record["review_notes"] = reason
    record["reviewed"] = True

    return True


# -----------------------------------------
# 8. Display progress
# -----------------------------------------

def show_progress(records):

    reviewed = sum(
        record["reviewed"]
        for record in records
    )

    total = len(records)

    percentage = reviewed / total * 100

    print("\n" + "=" * 70)
    print(
        f"Reviewed: {reviewed}/{total} "
        f"({percentage:.1f}%)"
    )
    print("=" * 70)


# -----------------------------------------
# 9. Main review program
# -----------------------------------------

def main():

    split = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "tuning"
    )

    if split not in ("tuning", "held_out"):
        raise ValueError(
            "Choose tuning or held_out"
        )

    filepath = EVAL_DIR / f"{split}.jsonl"

    records = load_jsonl(filepath)

    sections = load_jsonl(SECTIONS_FILE)

    lookup = {
        (section["act"], section["section"]): section
        for section in sections
    }

    print("\nLAW RAG EVALUATION REVIEW")
    print("Dataset:", split)

    show_progress(records)

    for record in records:

        if record["reviewed"]:
            continue

        print("\n" + "=" * 70)
        print("Question ID:", record["id"])
        print("Question:", record["question"])
        print("=" * 70)

        if record["answerable"]:

            show_candidate(record, lookup)

        else:

            print("\nCandidate label: UNSUPPORTED")

        while True:

            print("\nOptions")
            print("P - Inspect original PDF text")
            print("A - Review and approve")
            print("F - Flag for correction")
            print("S - Skip for now")
            print("Q - Save and quit")

            choice = input(
                "\nYour choice: "
            ).strip().lower()

            if choice == "p":

                if not record["answerable"]:

                    print(
                        "No candidate source assigned."
                    )
                    continue

                try:

                    page_number = int(
                        input("PDF page number: ")
                    )

                    show_pdf_page(
                        record["expected_act"],
                        page_number
                    )

                except ValueError:

                    print("Invalid page number.")

            elif choice == "a":

                if record["answerable"]:

                    approved = review_supported(record)

                else:

                    approved = review_unsupported(record)

                if approved:

                    save_progress(records, filepath)

                    print(
                        "\nReview saved successfully!"
                    )

                    show_progress(records)

                    break

            elif choice == "f":

                reason = input(
                    "What needs correction? "
                ).strip()

                if not reason:

                    print("Provide a reason.")
                    continue

                record["review_notes"] = (
                    "FLAGGED: " + reason
                )

                record["reviewed"] = False

                save_progress(records, filepath)

                print("Flag saved.")

                break

            elif choice == "s":

                print("Question skipped.")

                break

            elif choice == "q":

                save_progress(records, filepath)

                show_progress(records)

                print("Progress saved. Goodbye!")

                return

            else:

                print("Invalid option.")

    show_progress(records)

    remaining = [
        record["id"]
        for record in records
        if not record["reviewed"]
    ]

    if remaining:

        print("Pending review:", remaining)

    else:

        print("All questions reviewed!")


if __name__ == "__main__":
    main()