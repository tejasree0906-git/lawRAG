import json
import pymupdf

from extract import PDFS, RAW_DIR, OUTPUT_DIR


def main():

    with (OUTPUT_DIR / "pages.jsonl").open(
        encoding="utf-8"
    ) as file:
        pages = [json.loads(line) for line in file]

    print(f"Loaded {len(pages)} pages")

    passed = 0
    expected_total = 0

    for filename, act_name in PDFS.items():

        with pymupdf.open(RAW_DIR / filename) as doc:

            act_pages = [
                record for record in pages
                if record["act"] == act_name
            ]

            total = doc.page_count
            expected_total += total

            print(f"\n{act_name}")
            print(f"Original: {total}, Extracted: {len(act_pages)}")

            # Check individual page counts
            if len(act_pages) != total:
                raise ValueError(
                    f"Page count mismatch for {act_name}"
                )

            # Check page numbers
            page_numbers = [
                record["page"] for record in act_pages
            ]

            if any(type(n) is not int for n in page_numbers):
                raise ValueError(
                    f"Invalid page number type in {act_name}"
                )

            if sorted(page_numbers) != list(range(1, total + 1)):
                raise ValueError(
                    f"Missing or duplicate pages in {act_name}"
                )

            # Check for empty text
            for record in act_pages:
                if not record["text"].strip():
                    raise ValueError(
                        f"Empty text in {act_name}, "
                        f"page {record['page']}"
                    )

            # Select first, middle and last pages
            check_pages = [1, (total + 1) // 2, total]

            for page_num in check_pages:

                original = doc[page_num - 1].get_text()

                lines = original.splitlines()

                if lines and lines[0].strip() == str(page_num):
                    lines.pop(0)

                original = "\n".join(lines).strip()

                matches = [
                    record for record in act_pages
                    if record["page"] == page_num
                ]

                extracted = matches[0]["text"]

                # Compare original and extracted text
                if original == extracted:
                    print(f"Page {page_num}: PASS")
                    passed += 1

                else:
                    raise ValueError(
                        f"Text mismatch: {act_name}, "
                        f"page {page_num}"
                    )

    # Check overall record count
    if len(pages) != expected_total:
        raise ValueError("Total page count mismatch")

    print(f"\nQuality checks passed: {passed}/{len(PDFS) * 3}")
    print("All automated validation checks passed!")


if __name__ == "__main__":
    main()