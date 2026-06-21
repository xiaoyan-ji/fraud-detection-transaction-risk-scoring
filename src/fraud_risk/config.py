from dataclasses import dataclass
from pathlib import Path

RANDOM_STATE = 42
TARGET_COL = "isFraud"
TEST_SIZE = 0.25
SAMPLE_SIZE_DEFAULT = 300_000
SELECTED_THRESHOLD = 0.70
LOW_RISK_CUTOFF = 30
THRESHOLDS_TO_TEST = [0.10, 0.20, 0.30, 0.50, 0.70, 0.90]
DATA_FILENAME = "PS_20174392719_1491204439457_log.csv"


def resolve_project_root(start: Path | None = None) -> Path:
    root = (start or Path.cwd()).resolve()
    if (root / "data").exists():
        return root
    if (root.parent / "data").exists():
        return root.parent
    return root


@dataclass
class ProjectPaths:
    root: Path
    data_path: Path
    output_dir: Path
    table_dir: Path
    chart_dir: Path

    @classmethod
    def from_root(cls, root: Path | None = None) -> "ProjectPaths":
        project_root = resolve_project_root(root)
        output_dir = project_root / "outputs"
        table_dir = output_dir / "tables"
        chart_dir = output_dir / "charts"
        for directory in (table_dir, chart_dir):
            directory.mkdir(parents=True, exist_ok=True)
        return cls(
            root=project_root,
            data_path=project_root / "data" / "raw" / DATA_FILENAME,
            output_dir=output_dir,
            table_dir=table_dir,
            chart_dir=chart_dir,
        )
