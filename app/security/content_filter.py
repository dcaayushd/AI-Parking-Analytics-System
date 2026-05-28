from dataclasses import dataclass


@dataclass(frozen=True)
class ContentFilterResult:
    accepted: bool
    reason: str


class ContentFilter:
    SENSITIVE_MARKERS = ("password=", "secret=", "private_key", "-----BEGIN")

    def inspect(self, text: str) -> ContentFilterResult:
        lowered = text.lower()
        for marker in self.SENSITIVE_MARKERS:
            if marker.lower() in lowered:
                return ContentFilterResult(False, f"Sensitive marker detected: {marker}")
        return ContentFilterResult(True, "Content accepted.")
