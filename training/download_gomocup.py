from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

from .paths import GOMOCUP_ROOT

ARCHIVES = {
    2024: "https://gomocup.org/static/tournaments/2024/results/gomocup2024results.zip",
    2025: "https://gomocup.org/static/tournaments/2025/results/gomocup2025results.zip",
}


def download(url: str, destination: Path, overwrite: bool = False) -> None:
    if destination.is_file() and not overwrite:
        print(f"이미 존재하여 건너뜀: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    print(f"다운로드 중: {url}")
    try:
        urllib.request.urlretrieve(url, temporary)
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    print(f"저장 완료: {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Gomocup 15x15 자유형 대국이 포함된 공식 결과 ZIP 다운로드"
    )
    parser.add_argument(
        "--years",
        nargs="+",
        type=int,
        choices=sorted(ARCHIVES),
        default=sorted(ARCHIVES),
    )
    parser.add_argument("--output", type=Path, default=GOMOCUP_ROOT / "raw")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    for year in args.years:
        download(
            ARCHIVES[year],
            args.output / f"gomocup{year}results.zip",
            args.overwrite,
        )


if __name__ == "__main__":
    main()
