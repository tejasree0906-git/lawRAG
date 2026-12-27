"""Verify the local Acts. Only an explicit --fetch downloads missing PDFs for CI."""
import hashlib
import re
import sys
from pathlib import Path
from urllib.request import Request, urlopen

DATA = Path(__file__).resolve().parents[1] / "data"
FILES = {"information_technology_act_2000.pdf", "consumer_protection_act_2019.pdf", "rti_act_2005.pdf"}


def verify_pdfs(fetch=False):
    text = (DATA / "MANIFEST.md").read_text(encoding="utf-8")
    rows = re.findall(
        r"\[India Code PDF\]\((https://indiacode\.gov\.in/server/api/core/bitstreams/[\da-f-]+/content)\)"
        r"\s+- Local file .raw/([\w.]+).[^\n]*\n- Edition[^\n]*\n- \d+ pages\n- SHA-256 .([A-Fa-f0-9]{64}).",
        text,
    )
    if len(rows) != 3 or {name for _, name, _ in rows} != FILES:
        raise ValueError("Expected the three PDF links, names and hashes in data/MANIFEST.md")
    for url, name, expected in rows:
        path = DATA / "raw" / name
        missing = not path.is_file()
        if missing and fetch:
            with urlopen(Request(url, headers={"User-Agent": "LawRAG-CI/1.0"}), timeout=60) as response:
                body = response.read()
        elif missing:
            raise FileNotFoundError(f"Missing {name}. Run python tests/pdf_checks.py --fetch")
        else:
            body = path.read_bytes()
        if hashlib.sha256(body).hexdigest() != expected.lower():
            raise ValueError(f"SHA-256 mismatch for {name}. Check the PDF edition before changing anything.")
        if missing:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)
        print("Verified", name)


if __name__ == "__main__":
    verify_pdfs(fetch="--fetch" in sys.argv)
