"""Runtime configuration.

Design note: environment variables are read at *instantiation* time, never at
class-definition/import time. Reading ``os.getenv`` at import time silently
freezes whatever the environment happened to be when the module was first
imported, so later changes (tests, subprocesses, deploy-time secrets) are
ignored. ``Settings.from_env()`` re-reads every time, so the running system and
the tests observe the same values.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _root_default() -> Path:
    return Path(os.getcwd())


@dataclass(frozen=True)
class Settings:
    """Immutable settings snapshot. Build one via :meth:`from_env`."""

    lake_root: Path
    warehouse_path: Path
    seed: int
    source: str = "synthetic"  # "synthetic" | "csv" | "movielens"
    data_dir: Path | None = None  # where the csv and movielens files are

    @classmethod
    def from_env(cls, root: Path | None = None) -> Settings:
        """Read the environment *now* and return a fresh snapshot."""
        base = root if root is not None else Path(os.getenv("KINDRED_ROOT", str(_root_default())))
        lake = Path(os.getenv("KINDRED_LAKE", str(base / "lake")))
        warehouse = Path(os.getenv("KINDRED_WAREHOUSE", str(base / "warehouse" / "kindred.duckdb")))
        seed = int(os.getenv("KINDRED_SEED", "1729"))
        data_dir = os.getenv("KINDRED_DATA_DIR")
        return cls(
            lake_root=lake,
            warehouse_path=warehouse,
            seed=seed,
            source=os.getenv("KINDRED_SOURCE", "synthetic").strip().lower(),
            data_dir=Path(data_dir) if data_dir else None,
        )

    def ensure_dirs(self) -> None:
        self.lake_root.mkdir(parents=True, exist_ok=True)
        self.warehouse_path.parent.mkdir(parents=True, exist_ok=True)
