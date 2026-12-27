"""Run via stdin in an isolated disposable container with no credentials."""
import json
import os
from pathlib import Path
import sys

from docker import release
from app import app


def reject(action, message):
    try:
        action()
    except (RuntimeError, ValueError) as error:
        assert message in str(error), str(error)
        print("Correctly rejected", message)
    else:
        raise AssertionError("Accepted " + message)


def check_offline():
    assert sys.version_info[:2] == (3, 12) and os.getuid() != 0
    assert not os.environ.get("GROQ_API_KEY") and os.environ["HF_HUB_OFFLINE"] == "1"
    assert not any(Path(p).exists() for p in [
        ".env", ".streamlit/secrets.toml", ".git", "data/evaluation", "mlruns", "logs/requests.jsonl"
    ])
    release.verify_pdfs()
    release.verify()
    result = app.ask("Who has the right to obtain information under the RTI Act?")
    assert result["reason"] == "missing_api_key" and result["attempts"] == 0
    assert result["status"] == "service_error" and result["logged"]
    screen = app.present("Example", result, "1")
    assert not screen["claims"] and any(c["section"] == "3" for c in screen["cards"])
    print("Offline source fallback passed", app.BUILD)


def check_corruption():
    original = release.REPORT.read_text()
    for name, message in [
        ("dataset_hash", "Chunk hash mismatch"),
        ("index_sha256", "Index vector mismatch"),
        ("encoder_revision", "Encoder revision mismatch"),
    ]:
        info = json.loads(original)
        info[name] = "0" * 64
        release.REPORT.write_text(json.dumps(info))
        reject(release.verify, message)
    release.REPORT.write_text(original)
    with (release.DATA / "sections.jsonl").open("a") as out:
        out.write("\n")
    reject(release.verify, "Release file mismatch")
    with next(Path("data/raw").glob("*.pdf")).open("ab") as out:
        out.write(b"X")
    reject(release.verify_pdfs, "SHA-256 mismatch")


if __name__ == "__main__":
    # Only change the disposable container's private writable layer.
    if not Path("/.dockerenv").exists() or os.environ.get("DISPOSABLE_TEST") != "1":
        raise SystemExit("Requires a disposable Docker test container")
    check_offline()
    check_corruption()
