"""The suite runs with test doubles for all generation requests."""
import os
import pytest

os.environ.pop("GROQ_API_KEY", None)
os.environ["PYTHON_DOTENV_DISABLED"] = "1"
os.environ["ANONYMIZED_TELEMETRY"] = "False"


@pytest.fixture(autouse=True)
def prevent_live_groq(monkeypatch):
    import generate

    def forbidden(*args, **kwargs):
        pytest.fail("Tests must pass a fake Groq client")

    monkeypatch.setattr(generate, "Groq", forbidden)
    monkeypatch.setattr(generate, "load_dotenv", lambda *a, **kw: False)


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session, exitstatus):
    # A green CI result must include both real document-dependent checks.
    if not os.environ.get("LAWRAG_REQUIRE_QUALITY"):
        return
    reporter = session.config.pluginmanager.getplugin("terminalreporter")
    passed = {item.nodeid.split("::")[-1] for item in reporter.stats.get("passed", [])}
    required = {"test_real_search", "test_real_quality"}
    if required - passed or reporter.stats.get("skipped"):
        reporter.write_line("Quality gate failed. Missing or skipped tests: " + str(required - passed))
        if not exitstatus:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED
