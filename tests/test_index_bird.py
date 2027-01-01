"""The eleven BIRD dev databases, built once in a child process so peak memory is its own."""

import json
import subprocess
import sys
from pathlib import Path

from whichvalue.index import open_index
from whichvalue.types import ColumnRef

BUILD = """
import json, re, sys, time
from pathlib import Path
from whichvalue.index import build_index

databases = sorted(Path(sys.argv[1]).glob("dev_databases/*/*.sqlite"))
start = time.perf_counter()
folders = {d.stem: str(build_index(d, Path(sys.argv[2]), immutable=True)) for d in databases}
seconds = time.perf_counter() - start
# VmHWM restarts at exec, unlike ru_maxrss, so pytest's own memory is not counted.
peak_kib = int(re.search(r"VmHWM:\\s+(\\d+)", Path("/proc/self/status").read_text())[1])
print(json.dumps({"folders": folders, "seconds": seconds, "peak_mib": peak_kib / 1024}))
"""


def _side_files(root: Path) -> list[Path]:
    return [*root.rglob("*.sqlite-wal"), *root.rglob("*.sqlite-shm")]


def test_bird_index(bird_dir: Path, tmp_path: Path):
    root = tmp_path / "indexes"
    child = subprocess.run(
        [sys.executable, "-c", BUILD, str(bird_dir), str(root)],
        check=True,
        capture_output=True,
        text=True,
    )
    result = json.loads(child.stdout)
    indexes = {name: open_index(Path(folder)) for name, folder in result["folders"].items()}
    profiles = {name: {p.ref: p for p in index.profiles} for name, index in indexes.items()}
    values = sum(p.indexed_values for index in indexes.values() for p in index.profiles)
    size_mib = sum(f.stat().st_size for f in root.rglob("*") if f.is_file()) / 2**20
    print(
        f"\nBIRD: {values} values, {size_mib:.1f} MiB, "
        f"{result['seconds']:.1f} s, peak {result['peak_mib']:.0f} MiB"
    )

    assert len(indexes) == 11
    assert abs(values - 605_720) <= 6_057
    assert size_mib < 120
    assert result["seconds"] < 180
    assert result["peak_mib"] < 600
    label = profiles["toxicology"][ColumnRef("molecule", "label")]
    assert label.skipped is None and label.indexed_values > 0
    assert profiles["card_games"][ColumnRef("cards", "uuid")].skipped == "uuid"
    assert profiles["financial"][ColumnRef("loan", "status")].code_like
    assert _side_files(bird_dir) == []
