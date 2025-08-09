import yaml
import logging
import sys
from pathlib import Path


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(logging.Formatter(
    "%(asctime)s %(levelname)s:%(name)s: %(message)s"
))
logger.addHandler(handler)


_CONFIG_PATH = Path(__file__).parent / "config.yaml"
try:
    with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
        _config_data = yaml.safe_load(f)
    logger.info(f"Configuration loaded from {_CONFIG_PATH}")
except FileNotFoundError:
    logger.critical(f"Configuration file not found: {_CONFIG_PATH}")
    sys.exit(1)
except yaml.YAMLError as e:
    logger.critical(f"Error parsing configuration file: {e}")
    sys.exit(1)


def get(key_string: str, default=None):
    """
    Retrieve a value from the loaded configuration using dot notation.

    Example:
        get("video.input_path") -> "videos/input/aquarium.mp4"

    Args:
        key_string (str): e.g. "tracker.track_buffer"
        default: value to return if key is missing

    Returns:
        The config value or `default`.
    """
    parts = key_string.split(".")
    node = _config_data
    for part in parts:
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node if node is not None else default

VIDEO_INPUT_PATH   = get("video.input_path")
VIDEO_OUTPUT_PATH  = get("video.output_path")
FRAME_SIZE         = get("video.frame_size", [0, 0])

MODEL_FRAMEWORK    = get("model.framework")
MODEL_PATH         = get("model.path")
CONF_THRESHOLD     = get("model.confidence_threshold", 0.5)

TRACK_THRESH       = get("tracker.track_thresh", 0.5)
TRACK_BUFFER       = get("tracker.track_buffer", 120)
MATCH_IOU_THRESH   = get("tracker.match_thresh", 0.8)
REID_ENABLED       = get("tracker.reid_enabled", False)

SHOW_WINDOW        = get("app.show_window", True)
SAVE_OUTPUT        = get("app.save_output", True)
SEED               = get("app.seed", 42)
LOG_LEVEL          = get("app.log_level", "INFO").upper()

COUNTER_ENABLED    = get("counter.enabled", True)
