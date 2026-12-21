"""One image hit from a search client (fixture, fake, or live). Kept outside scraper so the public
snapshot can drop the legacy tkinter downloader without breaking discover.fetch."""

from typing import Any


class ImageResult:
    """Class to represent an image result from the search API"""

    def __init__(self, data: dict[str, Any]):
        self.url = data.get("original", "")
        self.title = data.get("title", "")
        self.source = data.get("source", "")
        self.thumbnail = data.get("thumbnail", "")
        self.page_url = data.get("link", "")
        self.position = data.get("position", 0)

    @property
    def is_valid(self) -> bool:
        """Check if the image result has a valid URL"""
        return bool(self.url)
