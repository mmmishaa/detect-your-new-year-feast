import argparse
import os
import subprocess
from pathlib import Path
from huggingface_hub import snapshot_download

from ny_feast.paths import BASE_PATH

ALL_DATASETS = ("coco", "lvis", "foodseg103", "cafsd")
CAFSD_REPO_URL = "https://huggingface.co/datasets/issai/Central_Asian_Food_Scenes_Dataset.git"

def download_foodseg103(target_dir):
    snapshot_download(
        repo_id="EduardoPacheco/FoodSeg103",
        repo_type="dataset",
        local_dir=target_dir
    )

def download_cafsd(target_dir):
    env = os.environ.copy()
    env["GIT_LFS_SKIP_SMUDGE"] = "1"
    if not (target_dir / ".git").exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", CAFSD_REPO_URL, str(target_dir)],
            env=env,
            check=True,
        )
    include_spec = ",".join([
        "data.yaml",
        "CAFSD/valid/labels/*.txt",
        "CAFSD/test/labels/*.txt",
        "CAFSD/train/labels_part1/*.txt",
        "CAFSD/train/labels_part2/*.txt",
        "CAFSD/train/labels_part3/*.txt",
        "CAFSD/train/labels_part4/*.txt",
    ])
    subprocess.run(
        ["git", "-C", str(target_dir), "-c", "lfs.concurrenttransfers=32", "lfs", "pull", f"--include={include_spec}"],
        check=True,
    )

DOWNLOADERS = {
    "foodseg103": download_foodseg103,
    "cafsd": download_cafsd,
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