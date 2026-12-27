import base64

import pandas as pd
import pytest

import attachments


@pytest.fixture(autouse=True)
def tmp_download_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(attachments, "DOWNLOAD_DIR", tmp_path)
    return tmp_path


def put(tmp_path, name, data: bytes, task_id="t1"):
    path = tmp_path / task_id / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def test_csv_becomes_a_table(tmp_download_dir):
    put(tmp_download_dir, "d.csv", b"a,b\n1,2\n")
    [block] = attachments.attachment_content("t1", "d.csv")
    assert block["type"] == "text" and "Attached file saved at" in block["text"] and "a  b" in block["text"]


def test_excel_shows_every_sheet(tmp_download_dir):
    path = tmp_download_dir / "t1" / "x.xlsx"
    path.parent.mkdir(parents=True)
    with pd.ExcelWriter(path) as w:
        pd.DataFrame({"a": [1]}).to_excel(w, sheet_name="One", index=False)
        pd.DataFrame({"b": [2]}).to_excel(w, sheet_name="Two", index=False)
    [block] = attachments.attachment_content("t1", "x.xlsx")
    assert "Sheet 'One'" in block["text"] and "Sheet 'Two'" in block["text"]


def test_plain_text_and_code(tmp_download_dir):
    put(tmp_download_dir, "s.py", b"print('hi')")
    assert "print('hi')" in attachments.attachment_content("t1", "s.py")[0]["text"]


@pytest.mark.parametrize("name,media", [("p.PNG", "image/png"), ("p.jpg", "image/jpeg"), ("p.webp", "image/webp")])
def test_images_are_sent_as_base64(tmp_download_dir, name, media):
    put(tmp_download_dir, name, b"\x89bytes")
    note, image = attachments.attachment_content("t1", name)
    assert image["type"] == "image" and image["source"]["media_type"] == media
    assert base64.b64decode(image["source"]["data"]) == b"\x89bytes"


def test_pdf_is_sent_as_document(tmp_download_dir):
    put(tmp_download_dir, "f.pdf", b"%PDF")
    _, doc = attachments.attachment_content("t1", "f.pdf")
    assert doc["type"] == "document" and doc["source"]["media_type"] == "application/pdf"


def test_audio_is_transcribed(tmp_download_dir, monkeypatch):
    put(tmp_download_dir, "a.mp3", b"snd")
    monkeypatch.setattr(attachments, "transcribe", lambda path: "hello there")
    [block] = attachments.attachment_content("t1", "a.mp3")
    assert "Transcript of the audio" in block["text"] and "hello there" in block["text"]


def test_download_failure_is_reported_not_raised(monkeypatch):
    def boom(*a):
        raise RuntimeError("no network")
    monkeypatch.setattr(attachments, "download", boom)
    [block] = attachments.attachment_content("t1", "f.csv")
    assert "downloading it failed: no network" in block["text"]


class Resp:
    def __init__(self, ok, content=b""):
        self.ok, self.content = ok, content


def test_download_saves_from_course_server_then_caches(tmp_download_dir, monkeypatch):
    calls = []
    monkeypatch.setattr(attachments.requests, "get", lambda url, timeout: calls.append(url) or Resp(True, b"data"))
    path = attachments.download("t9", "f.txt")
    assert path.read_bytes() == b"data" and calls == [f"{attachments.GAIA_API_URL}/files/t9"]
    attachments.download("t9", "f.txt")
    assert len(calls) == 1  # second call is served from disk


def test_download_falls_back_to_hf_dataset(tmp_download_dir, monkeypatch, tmp_path_factory):
    monkeypatch.setattr(attachments.requests, "get", lambda url, timeout: Resp(False))
    cached = tmp_path_factory.mktemp("hf") / "f.txt"
    cached.write_bytes(b"from hf")
    seen = {}

    def fake_hub(repo, filename, repo_type, token):
        seen.update(repo=repo, filename=filename, repo_type=repo_type)
        return str(cached)

    monkeypatch.setattr(attachments, "hf_hub_download", fake_hub)
    assert attachments.download("t2", "f.txt").read_bytes() == b"from hf"
    assert seen == {"repo": "gaia-benchmark/GAIA", "filename": "2023/validation/f.txt", "repo_type": "dataset"}
