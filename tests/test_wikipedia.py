import pytest

from tools.wikipedia import page, search


class FakeResponse:
    def __init__(self, data):
        self._data = data

    def json(self):
        return self._data


def patch_get(monkeypatch, module, *responses):
    """Make module.requests.get return the given payloads in order; record the params used."""
    sent = []
    queue = list(responses)

    def get(url, params, headers, timeout):
        sent.append(params)
        return FakeResponse(queue.pop(0))

    monkeypatch.setattr(module.requests, "get", get)
    return sent


def test_search_formats_results_and_strips_html(monkeypatch):
    patch_get(monkeypatch, search, {"query": {"search": [
        {"title": "Cat", "snippet": 'A <span class="x">cat</span> is small'}]}})
    assert search.wikipedia_search.invoke({"query": "cat"}) == "- Cat: A cat is small"


def test_search_no_results(monkeypatch):
    patch_get(monkeypatch, search, {"query": {"search": []}})
    assert search.wikipedia_search.invoke({"query": "zzz"}) == "No results."


HTML = ('<p>Intro<sup class="reference">[1]</sup></p><span class="mw-editsection">edit</span>'
        '<div class="navbox">nav</div><table><tr><th>A</th></tr><tr><td>1</td></tr></table>')


def test_page_cleans_html_to_markdown(monkeypatch):
    sent = patch_get(monkeypatch, page, {"parse": {"text": HTML}})
    out = page.wikipedia_page.invoke({"title": "Cat"})
    assert "Intro" in out and "[1]" not in out and "nav" not in out and "edit" not in out
    assert "| A |" in out and "| 1 |" in out
    assert sent[0]["page"] == "Cat" and "oldid" not in sent[0]


def test_page_api_error(monkeypatch):
    patch_get(monkeypatch, page, {"error": {"info": "missing"}})
    assert page.wikipedia_page.invoke({"title": "Nope"}) == "Wikipedia error: missing"


def test_page_is_truncated(monkeypatch):
    patch_get(monkeypatch, page, {"parse": {"text": "<p>" + "a" * (page.MAX_CHARS + 100) + "</p>"}})
    out = page.wikipedia_page.invoke({"title": "Big"})
    assert out.endswith("[Page cut here: it is longer than this.]")
    assert len(out) < page.MAX_CHARS + 100


def test_page_as_of_date_reads_old_revision(monkeypatch):
    sent = patch_get(monkeypatch, page,
                     {"query": {"pages": [{"revisions": [{"revid": 42}]}]}},
                     {"parse": {"text": "<p>old</p>"}})
    assert "old" in page.wikipedia_page.invoke({"title": "Cat", "as_of_date": "2022-12-31"})
    assert sent[0]["rvstart"] == "2022-12-31T23:59:59Z"
    assert sent[1]["oldid"] == 42


def test_revision_on_raises_when_page_did_not_exist(monkeypatch):
    patch_get(monkeypatch, page, {"query": {"pages": [{"missing": True}]}})
    with pytest.raises(ValueError, match="No version of 'X'"):
        page.revision_on("X", "2001-01-01")
