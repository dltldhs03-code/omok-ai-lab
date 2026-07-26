from __future__ import annotations

import argparse
import json
import re
import zipfile
from pathlib import Path

from .dataset import completed_winner
from .paths import GOMOCUP_ROOT

MOVE_RE = re.compile(r"^(\d+),(\d+),-?\d+$")


def parse_psq(text: str) -> list[int] | None:
    sequence: list[int] = []
    for line in text.splitlines()[1:]:
        match = MOVE_RE.match(line.strip())
        if not match:
            if sequence:
                break
            continue
        x, y = int(match.group(1)), int(match.group(2))
        if not (1 <= x <= 15 and 1 <= y <= 15):
            return None
        point = (y - 1) * 15 + (x - 1)
        sequence.append(point if len(sequence) % 2 == 0 else -point)
    return sequence if sequence and completed_winner(sequence) is not None else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Gomocup PSQ를 학습용 JSONL로 변환")
    parser.add_argument(
        "--input",
        default=str(GOMOCUP_ROOT / "raw"),
    )
    parser.add_argument(
        "--output",
        default=str(GOMOCUP_ROOT / "processed" / "games.jsonl"),
    )
    args = parser.parse_args()
    source = Path(args.input)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    games: set[tuple[int, ...]] = set()
    rejected = 0
    for archive_path in sorted(source.glob("*.zip")):
        with zipfile.ZipFile(archive_path) as archive:
            for name in archive.namelist():
                if not (
                    name.endswith(".psq")
                    and name.startswith(("Freestyle15_1/", "Freestyle15_2/"))
                ):
                    continue
                text = archive.read(name).decode("utf-8", errors="replace")
                sequence = parse_psq(text)
                if sequence is None:
                    rejected += 1
                else:
                    games.add(tuple(sequence))
    with output.open("w", encoding="utf-8") as handle:
        for sequence in sorted(games):
            handle.write(json.dumps(list(sequence), separators=(",", ":")) + "\n")
    print(f"Gomocup 변환 완료: {len(games):,}판, 제외 {rejected:,}판")
    print(output)


if __name__ == "__main__":
    main()
