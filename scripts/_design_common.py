"""Shared loader for the Appendix A design scripts."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from digital_twin import data  # noqa: E402
from digital_twin.config import DEFAULT_DATA_PATH  # noqa: E402


def load_partitions(path=DEFAULT_DATA_PATH):
    parts = data.make_partitions(data.load_and_prepare(path))
    data.verify_partitions(parts)
    return parts
