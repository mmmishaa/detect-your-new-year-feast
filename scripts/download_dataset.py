import argparse
from pathlib import Path
from huggingface_hub import snapshot_download

from ny_feast.paths import BASE_PATH

ALL_DATASETS = ("coco", "lvis", "foodseg103")

def download_foodseg103(target_dir):
    snapshot_download(
        repo_id="EduardoPacheco/FoodSeg103",
        repo_type="dataset",
        local_dir=target_dir
    )

DOWNLOADERS = {
    "foodseg103": download_foodseg103,
}

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=[*ALL_DATASETS, "all"],
        default=["all"]
    )

    return parser.parse_args()

def main() -> None:
    args = parse_args()
    selected = (ALL_DATASETS if "all" in args.sources else list(dict.fromkeys(args.sources)))

    for source in selected:
        target_dir = BASE_PATH / "data" / source
        target_dir.mkdir(parents=True, exist_ok=True)
        DOWNLOADERS[source](target_dir)

if __name__ == "__main__":
    main()