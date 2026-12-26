from pathlib import Path

BASE_PATH = Path(__file__).resolve().parent.parent.parent
CODE_PATH = Path(__file__).resolve().parent

CONFIGS_PATH = BASE_PATH / "configs"
STATIC_PATH = CODE_PATH / "app" / "static"
WEIGHTS_PATH = BASE_PATH / "weights"