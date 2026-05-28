from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from fastapi import UploadFile

from app.config import settings

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv"}


class MediaStorage:
    def __init__(self, root: Path | str | None = None) -> None:
        self.root = Path(root or settings.upload_dir)
        self.root.mkdir(parents=True, exist_ok=True)

    async def save_upload(self, upload: UploadFile, kind: str) -> Path:
        suffix = Path(upload.filename or "").suffix.lower()
        allowed = IMAGE_SUFFIXES if kind == "image" else VIDEO_SUFFIXES
        if suffix not in allowed:
            raise ValueError(f"Unsupported {kind} suffix: {suffix or '<none>'}")
        destination = self.root / f"{kind}-{uuid4().hex}{suffix}"
        data = await upload.read()
        if not data:
            raise ValueError("Uploaded file is empty.")
        destination.write_bytes(data)
        return destination
