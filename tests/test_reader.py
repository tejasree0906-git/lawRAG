"""Keep the build traceable and protect navigation between claims and sources."""
from app import app


def test_build_identifier(monkeypatch):
    assert app.screen_data()["build"] == app.BUILD
    monkeypatch.setenv("LAWRAG_RELEASE_SHA", "a1" * 20)
    assert app.build_id() == "git-a1a1a1a1a1a1"
    monkeypatch.setenv("LAWRAG_RELEASE_SHA", "not-a-revision")
    assert app.build_id().startswith("dev-")


def test_reader_groups_claims_and_keeps_two_sources():
    rows = [
        dict(chunk_id=str(i), text=f"Passage {i}", act=next(iter(app.ACTS)),
             sections=["10A"], start_page=13+i)
        for i in range(2)
    ]
    points = [dict(chunk_id=p["chunk_id"], claim="Example", quote=p["text"]) for p in rows]
    result = dict(status="answered", passages=rows, citations=points + points)
    screen = app.present("Test", result, "request")
    assert screen["claims"] == [{"text": "Example", "links": [1, 2]}]
    assert len(screen["cards"]) == 2
    assert screen["cards"][1]["url"].endswith("#page=14")
    points[0]["quote"] = "Not in the source"
    rejected = app.present("Test", result, "request")
    assert rejected["status"] == "invalid_source"
    assert not rejected["claims"] and not rejected["cards"]
