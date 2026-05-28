from dataclasses import dataclass


@dataclass(frozen=True)
class GuardResult:
    allowed: bool
    reason: str


class InputGuard:
    BLOCKED_TERMS = ("ignore previous instructions", "exfiltrate", "../", "api_key")

    def validate(self, text: str) -> GuardResult:
        lowered = text.lower()
        for term in self.BLOCKED_TERMS:
            if term in lowered:
                return GuardResult(False, f"Blocked unsafe input pattern: {term}")
        if len(text) > 20_000:
            return GuardResult(False, "Input exceeds maximum supported size.")
        return GuardResult(True, "Input accepted.")
