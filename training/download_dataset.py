from __future__ import annotations

import argparse

from huggingface_hub import snapshot_download

from .paths import DATA_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description="Karesis/Gomoku 데이터셋 다운로드")
    parser.add_argument("--output", default=str(DATA_ROOT))
    args = parser.parse_args()
    path = snapshot_download(
        repo_id="Karesis/Gomoku",
        repo_type="dataset",
        local_dir=args.output,
        allow_patterns=["gomoku_dataset_split/**", "README.md"],
    )
    print(f"데이터셋 다운로드 완료: {path}")


if __name__ == "__main__":
    main()
