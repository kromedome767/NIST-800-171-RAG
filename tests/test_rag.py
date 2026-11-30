"""Tests run offline against the committed copy of NIST's catalog in data/.

Run with:  pytest
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

from nist_rag.answer import SYSTEM_PROMPT, ask, build_user_prompt
from nist_rag.catalog import RAW_PATH, _item_label, parse_catalog
from nist_rag.llm import ClaudeBackend, OllamaBackend, get_backend
from nist_rag.search import Index, extract_ids, tokenize_query


@pytest.fixture(scope="module")
def reqs():
    return parse_catalog(json.loads(RAW_PATH.read_text(encoding="utf-8")))


@pytest.fixture(scope="module")
def index(reqs):
    return Index(reqs)


# ---------- ingestion ----------

def test_catalog_counts(reqs):
    # Rev 3 numbering runs to 130 entries; 97 are active requirements.
    assert len(reqs) == 130
    assert sum(not r.withdrawn for r in reqs) == 97
    assert len({r.req_id for r in reqs}) == 130


def test_parameters_rendered_nist_style(reqs):
    acct = next(r for r in reqs if r.req_id == "03.01.01")
    assert "{{" not in acct.statement
    assert "[Assignment: organization-defined time period]" in acct.statement


def test_withdrawn_points_to_replacement(reqs):
    r = next(r for r in reqs if r.req_id == "03.01.14")
    assert r.withdrawn and "03.01.12" in r.withdrawn_note


@pytest.mark.parametrize("pid,label", [
    ("SR-03.01.01.c", "c."), ("SR-03.01.01.c.02", "2."), ("SR-03.01.01", ""),
])
def test_item_labels(pid, label):
    assert _item_label(pid) == label


# ---------- retrieval ----------

@pytest.mark.parametrize("query,expected", [
    ("Do we need MFA for privileged accounts?", "03.05.03"),
    ("sanitize media before disposal", "03.08.03"),
    ("incident response testing", "03.06.03"),
    ("how often do we patch", "03.14.01"),
    ("password complexity rules", "03.05.07"),
])
def test_top_hit(index, query, expected):
    assert index.search(query, k=1)[0].requirement.req_id == expected


def test_relevant_in_top_k(index):
    ids = [h.requirement.req_id for h in index.search("how long do we keep audit logs", k=3)]
    assert "03.03.03" in ids  # Audit Record Generation covers retention


@pytest.mark.parametrize("q,ids", [
    ("what is 3.1.1", ["03.01.01"]),
    ("compare 03.05.03 and 3.13.8", ["03.05.03", "03.13.08"]),
    ("nothing here", []),
])
def test_extract_ids(q, ids):
    assert extract_ids(q) == ids


def test_id_lookup_is_first_and_clean(index):
    hits = index.search("what is 3.1.1", k=5)
    assert hits[0].requirement.req_id == "03.01.01"
    assert hits[0].reason == "id match"
    assert len(hits) == 1  # the numbers alone shouldn't drag in keyword noise


def test_withdrawn_excluded_by_default(index):
    assert all(not h.requirement.withdrawn for h in index.search("account management", k=20))


def test_synonyms_expand():
    assert "authent" in " ".join(tokenize_query("MFA"))


# ---------- generation ----------

class FakeBackend:
    name = "fake"

    def __init__(self, reply):
        self.reply, self.seen = reply, None

    def complete(self, system, user):
        self.seen = (system, user)
        return self.reply


def test_prompt_contains_excerpts_and_rules(index):
    fake = FakeBackend("MFA is required [03.05.03].")
    ans = ask("Do we need MFA?", index, fake)
    system, user = fake.seen
    assert system == SYSTEM_PROMPT and "ONLY" in system
    assert '<requirement id="03.05.03">' in user
    assert ans.cited_ids == ["03.05.03"] and ans.uncited_sources == []


def test_flags_citations_not_in_context(index):
    ans = ask("Do we need MFA?", index, FakeBackend("See [03.05.03] and [03.99.99]."))
    assert ans.uncited_sources == ["03.99.99"]


def test_build_user_prompt_orders_question_last(index):
    prompt = build_user_prompt("Q?", index.search("mfa", k=2))
    assert prompt.rstrip().endswith("Question: Q?")


# ---------- backends (no network, no API key) ----------

def test_ollama_backend_against_mock_server():
    received = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received["path"] = self.path
            received["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            # Response shape from Ollama's docs (non-streaming /api/chat).
            out = json.dumps({"model": "llama3.2", "done": True,
                              "message": {"role": "assistant", "content": "hi [03.05.03]"}})
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(out.encode())

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        be = OllamaBackend(model="llama3.2", host=f"http://127.0.0.1:{srv.server_port}")
        assert be.complete("sys", "usr") == "hi [03.05.03]"
        assert received["path"] == "/api/chat"
        assert received["body"]["stream"] is False
        assert received["body"]["messages"][0] == {"role": "system", "content": "sys"}
    finally:
        srv.shutdown()


def test_ollama_unreachable_gives_helpful_error():
    be = OllamaBackend(host="http://127.0.0.1:9", timeout=2)
    with pytest.raises(RuntimeError, match="ollama serve"):
        be.complete("s", "u")


def test_claude_backend_request_shape(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    be = ClaudeBackend(model="claude-test")
    captured = {}

    def fake_create(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="ok [03.05.03]")])

    monkeypatch.setattr(be.client.messages, "create", fake_create)
    assert be.complete("sys", "usr") == "ok [03.05.03]"
    assert captured["system"] == "sys" and captured["model"] == "claude-test"
    assert captured["messages"] == [{"role": "user", "content": "usr"}]


def test_get_backend_rejects_unknown():
    with pytest.raises(ValueError):
        get_backend("gpt")
