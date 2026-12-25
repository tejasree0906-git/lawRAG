import pymupdf
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PDFS = {
    "rti_act_2005.pdf": "Right to Information Act, 2005",
    "consumer_protection_act_2019.pdf": "Consumer Protection Act, 2019",
    "information_technology_act_2000.pdf": "Information Technology Act, 2000"
}

def extract_pages():

    pages = []

    for filename, act_name in PDFS.items():

        pdf_path = RAW_DIR / filename

        with pymupdf.open(pdf_path) as doc:

            print(f"Processing {act_name}: {doc.page_count} pages")

            for page_num, page in enumerate(doc, start=1):

                text = page.get_text()

                lines = text.splitlines()

                if lines and lines[0].strip() == str(page_num):
                    lines.pop(0)

                text = "\n".join(lines).strip()

                if not text:
                    raise ValueError(
                        f"Empty page: {act_name}, page {page_num}"
                    )

                record = {
                    "act": act_name,
                    "page": page_num,
                    "text": text
                }

                pages.append(record)

    return pages

def save_pages(pages):

    output_file = OUTPUT_DIR / "pages.jsonl"

    with output_file.open("w", encoding="utf-8") as file:

        for record in pages:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Saved {len(pages)} pages to {output_file}")

def main():

    pages = extract_pages()

    if len(pages) != 111:
        raise ValueError(
            f"Expected 111 pages, found {len(pages)}"
        )

    save_pages(pages)


if __name__ == "__main__":
    main() 