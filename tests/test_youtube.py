from types import SimpleNamespace

from tools import youtube


class FakeApi:
    calls = []

    def fetch(self, video_id, languages):
        FakeApi.calls.append((video_id, languages))
        return [SimpleNamespace(start=0.4, text="hello"), SimpleNamespace(start=12.6, text="world")]


def test_extracts_id_from_both_url_styles(monkeypatch):
    monkeypatch.setattr(youtube, "YouTubeTranscriptApi", FakeApi)
    for url in ("https://www.youtube.com/watch?v=abcdefghijk&t=3", "https://youtu.be/abcdefghijk"):
        out = youtube.youtube_transcript.invoke({"video_url": url})
        assert out == "[0s] hello\n[13s] world"
    assert {c[0] for c in FakeApi.calls} == {"abcdefghijk"}


def test_url_without_video_id(monkeypatch):
    monkeypatch.setattr(youtube, "YouTubeTranscriptApi", FakeApi)
    assert "Could not find a video id" in youtube.youtube_transcript.invoke({"video_url": "https://example.com"})
