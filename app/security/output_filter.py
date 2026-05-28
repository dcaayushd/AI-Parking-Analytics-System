import re


class OutputFilter:
    SECRET_PATTERNS = [
        re.compile(r"(?i)(api[_-]?key|token|secret)\s*[:=]\s*['\"]?[^'\"\s]+"),
        re.compile(r"postgresql://[^@\s]+@"),
    ]

    def redact(self, text: str) -> str:
        redacted = text
        for pattern in self.SECRET_PATTERNS:
            redacted = pattern.sub("[REDACTED]", redacted)
        return redacted
