from pathlib import Path


class CodeSearchTool:
    def __init__(self, root: Path | str = ".") -> None:
        self.root = Path(root)

    def search(self, term: str, suffix: str = ".py") -> list[Path]:
        matches: list[Path] = []
        lowered = term.lower()
        for path in self.root.rglob(f"*{suffix}"):
            if ".venv" in path.parts:
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            if lowered in text.lower():
                matches.append(path)
        return matches
