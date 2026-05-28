from pathlib import Path


def main() -> None:
    for directory in [
        Path("data/raw"),
        Path("data/processed"),
        Path("data/index_config"),
        Path("evaluation/eval_results"),
    ]:
        directory.mkdir(parents=True, exist_ok=True)
    print("Seed directories are ready.")


if __name__ == "__main__":
    main()
