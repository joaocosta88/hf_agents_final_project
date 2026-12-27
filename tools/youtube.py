import re

from langchain_core.tools import tool
from youtube_transcript_api import YouTubeTranscriptApi


@tool
def youtube_transcript(video_url: str) -> str:
    """Get the spoken transcript of a YouTube video, with timestamps in seconds.

    It only covers what is said. It cannot describe what is shown on screen.
    """
    match = re.search(r"(?:v=|youtu\.be/)([\w-]{11})", video_url)
    if not match:
        return f"Could not find a video id in {video_url!r}. Pass the full YouTube URL."
    transcript = YouTubeTranscriptApi().fetch(match.group(1), languages=["en"])
    return "\n".join(f"[{line.start:.0f}s] {line.text}" for line in transcript)
