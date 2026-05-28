from contextlib import contextmanager
from dataclasses import dataclass, field
from time import perf_counter
from typing import Iterator


@dataclass
class Span:
    name: str
    attributes: dict[str, str] = field(default_factory=dict)
    duration_ms: float | None = None


class Tracer:
    def __init__(self) -> None:
        self.spans: list[Span] = []

    @contextmanager
    def span(self, name: str, **attributes: str) -> Iterator[Span]:
        span = Span(name=name, attributes=attributes)
        start = perf_counter()
        try:
            yield span
        finally:
            span.duration_ms = (perf_counter() - start) * 1000
            self.spans.append(span)
